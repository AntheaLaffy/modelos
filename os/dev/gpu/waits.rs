// SPDX-License-Identifier: MIT
//! CPU lowering of side-effect-free waits into device semaphores.
//! Wait kernels are not scheduled: FE commands continue their original edge.
//! Owners admit the production entry,
//! live CB operands, publication partition and bounded flag domain separately.
use crate::gpu::{dma, launch, Error, Result};

/// FE packets per patch and bytes per paired SYS timestamp record.
pub const COMMAND_WORDS: usize = 34;
pub const RECORD_BYTES: usize = 32;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cut {
    pub producer: u32,
    pub consumer: u32,
    pub flag: u64,
    pub value: u32,
    /// 0: replace SCHEDULE edge; 1: replace one counter2 DECREMENT arrival.
    pub mode: u32,
}

fn word(q: &[u8], index: usize, at: usize) -> u32 {
    u32::from_le_bytes(q[index*512+at*4..index*512+at*4+4].try_into().unwrap())
}
fn put(q: &mut [u8], index: usize, at: usize, value: u32) {
    q[index*512+at*4..index*512+at*4+4].copy_from_slice(&value.to_le_bytes());
}

/// A pure wait writes no QMD releases and has one continuation. FE can
/// perform that original SCHEDULE/DECREMENT after the same readiness fence.
/// The publication and producer gates subsume a wait's counter join; neither
/// arrival schedules a dormant wait descriptor in the hardware scheduler.
fn continuation(q: &[u8], count: usize, va: u64, wait: usize) -> Result<(u64, u32)> {
    let edge = word(q, wait, 10);
    let action = (edge >> 17) & 7;
    let target = u64::from(word(q, wait, 12)) << 8;
    if word(q, wait, 9) & 0x10001 != 0 || edge & 0x10000 == 0 ||
        edge & 0x1000000 != 0 || !matches!(action, 1 | 4) ||
        target < va || (target - va) % 512 != 0 ||
        (target - va) / 512 >= count as u64 {
        return Err(Error::Invalid);
    }
    Ok((target, if action == 4 { 7 } else { 9 }))
}

/// Only the witnessed nonblocking compute packets are admitted. Inserting
/// waits after an earlier WFI/host acquire/model join could deadlock its graph.
/// Inline QMDs must equal their private relocated descriptors; reject cuts
/// whose producer is uploaded inline rather than silently restoring its edge.
fn commands(q: &[u8], count: usize, va: u64, p: &[u32], ranks: &[u32], cuts: &[Cut]) -> Result<()> {
    if p.len()<5 || p[p.len()-5]!=0x200426c0 || p[p.len()-1]&!4!=0 {
        return Err(Error::Invalid);
    }
    let mut at=0;let mut current=None;let mut previous_join=None;let mut joins=0;
    while at<p.len() {
        let h=p[at];let op=h>>29;let sub=(h>>13)&7;
        let method=(h&8191)*4;let n=((h>>16)&8191) as usize;
        if h==0 {at+=1;continue;}
        if sub!=1 || n==0 || n>p.len()-at-1 {return Err(Error::Invalid);}
        let valid=match (op,method,n) {
            (1,0x318,98)=>{
                // CEC0 INLINE_SIZE(30)=1 selects the witnessed 384-byte QMD.
                if p[at+1]&!0x1ff!=1<<30 {return Err(Error::Invalid);}
                let address=((u64::from(p[at+1]&0x1ff)<<32)|u64::from(p[at+2]))<<8;
                if address<va || (address-va)%512!=0 {return Err(Error::Invalid);}
                let index=((address-va)/512) as usize;
                if index>=count || cuts.iter().any(|c|c.producer as usize==index || c.consumer as usize==index) {
                    return Err(Error::Invalid);
                }
                for k in 0..96 {
                    if p[at+3+k]!=word(q,index,k) {return Err(Error::Invalid);}
                }
                current=None;
                true
            },
            (1,0x2b4,1)=>{
                let address=u64::from(p[at+1])<<8;
                if address<va || (address-va)%512!=0 || (address-va)/512>=count as u64 {
                    return Err(Error::Invalid);
                }
                let index=((address-va)/512) as u32;current=Some(index);
                !cuts.iter().any(|c|c.consumer==index && c.mode==0)
            },
            (1,0x2c0,1)=>{
                if p[at+1]!=7 {return Err(Error::Invalid);}
                let index=current.ok_or(Error::Invalid)?;
                if let Ok(cut)=cuts.binary_search_by_key(&ranks[index as usize],|c|ranks[c.consumer as usize]) {
                  if cuts[cut].consumer==index {
                    if cuts[cut].mode!=1 || previous_join.is_some_and(|old|old>=ranks[index as usize]) {
                        return Err(Error::Invalid);
                    }
                    previous_join=Some(ranks[index as usize]);joins+=1;
                  }
                }
                true
            },
            (1,0x188,2)|(1,0x180,2)|(1,0x1b0,1)|
            (3,0x1b4,_)|(1,0x1698,1)=>true,
            (1,0x1b00,4)=>at+5==p.len(),
            _=>false,
        };
        if !valid {return Err(Error::Invalid);}
        at+=n+1;
    }
    if joins!=cuts.iter().filter(|c|c.mode==1).count() {return Err(Error::Invalid);}
    Ok(())
}

/// The original publication itself precedes the appended FE gates. Its
/// first counter-2 arrival is therefore a satisfied ordering dependency, not
/// work to leave resident in the hardware scheduler. Remove both address/load
/// and arrival packets for that dormant wait. Validation has already proved
/// their encoding, unique arrival and publication ownership.
fn remove_wait_arrivals(p: &mut [u32], ranks: &[u32], cuts: &[Cut], va: u64) {
    let mut at=0;let mut current=None;
    while at<p.len() {
        let h=p[at];
        if h==0 {at+=1;continue;}
        let n=((h>>16)&8191) as usize;
        let method=(h&8191)*4;
        if h>>29==1 && method==0x2b4 && n==1 {
            let index=((u64::from(p[at+1])<<8)-va)/512;
            current=Some((index as usize,at));
        } else if h>>29==1 && method==0x2c0 && n==1 {
            if let Some((index,load))=current {
                if let Ok(c)=cuts.binary_search_by_key(&ranks[index],|c|ranks[c.consumer as usize]) {
                    if cuts[c].consumer as usize==index && cuts[c].mode==1 {
                        p[load..load+2].fill(0);
                        p[at..at+2].fill(0);
                    }
                }
            }
        } else if h>>29==1 && method==0x318 {current=None;}
        at+=n+1;
    }
}

impl Cut {
    /// A Graph Image's `Wait` record is exactly a cut: the same producer,
    /// consumer, publication mode, flag and value. The Image carries the
    /// dependency; this is where it becomes a command.
    pub fn from_wait(w: crate::image::GraphWait) -> Self {
        Self {
            producer: w.producer,
            consumer: w.consumer,
            flag: w.flag,
            value: w.value,
            mode: w.mode,
        }
    }
}

/// Every wait one Template publishes, in the Image's order, into `out`.
/// `rank[i]` is the QMD rank of template index `i`, which `apply` needs to
/// order cuts; the caller stages both, since the Image is read-only.
pub fn cuts(template: &crate::image::GraphTemplate<'_>, out: &mut [Cut]) -> Result<usize> {
    let count = template.waits() as usize;
    if count > out.len() {
        return Err(Error::Bounds);
    }
    for (i, slot) in out[..count].iter_mut().enumerate() {
        *slot = Cut::from_wait(template.wait(i as u32).map_err(|_| Error::Invalid)?);
    }
    Ok(count)
}

/// Fresh, private CPU staging only. Validation precedes every write. Signals
/// are disjoint 32-byte paired timestamp records held with all operands until the
/// original MODEL+CPU final fence, not merely a FIFO publication tail.
/// Cuts are strictly topological, owned by this publication, and cannot cross
/// a future publication's CPU/model preparation dependency.
pub fn apply(q: &mut [u8], count: usize, va: u64, p: &mut [u32], used: usize,
             signals: &mut [u8], signal_va: u64, ranks: &[u32], cuts: &[Cut]) -> Result<usize> {
    if count==0 || count>q.len()/512 || va==0 || va&255!=0 ||
        va>=1<<40 || count as u64>((1u64<<40)-va)/512 || used>p.len() ||
        cuts.is_empty() || cuts.len()>signals.len()/RECORD_BYTES || signal_va==0 ||
        signal_va&15!=0 || signal_va>=1<<57 ||
        cuts.len() as u64>((1u64<<57)-signal_va)/RECORD_BYTES as u64 || ranks.len()!=count ||
        ranks.iter().any(|&rank|rank as usize>=count) {
        return Err(Error::Invalid);
    }
    let added=cuts.len().checked_mul(COMMAND_WORDS).ok_or(Error::Bounds)?;
    if added>p.len()-used {return Err(Error::Bounds);}
    let signal_end=signal_va+cuts.len() as u64*RECORD_BYTES as u64;
    if signal_va<va+count as u64*512 && va<signal_end {return Err(Error::Invalid);}
    for (i,c) in cuts.iter().enumerate() {
        if c.producer as usize>=count || c.consumer as usize>=count || c.producer==c.consumer ||
            (i!=0 && ranks[cuts[i-1].consumer as usize]>=ranks[c.consumer as usize]) {return Err(Error::Invalid);}
    }
    for i in 0..count {
        if (word(q,i,14)>>20)&15!=5 {return Err(Error::Invalid);}
        for k in 0..2 {
            if word(q,i,10)&(1<<(16+8*k))==0 {continue;}
            let target=u64::from(word(q,i,12+k))<<8;
            if target<va || (target-va)%512!=0 ||
                (target-va)/512>=count as u64 {
                return Err(Error::Invalid);
            }
            let consumer=((target-va)/512) as u32;
            if ranks[consumer as usize]<=ranks[i] {return Err(Error::Invalid);}
            // Each cut below proves its producer's enabled edge0. Therefore
            // any other edge into that consumer would be a second arrival.
            // Validate once per graph edge, not once per cut per graph.
            if let Ok(index)=cuts.binary_search_by_key(&ranks[consumer as usize],|c|ranks[c.consumer as usize]) {
                if cuts[index].consumer==consumer && (cuts[index].producer as usize!=i || k!=0) {return Err(Error::Invalid);}
            }
        }
    }
    for (i,c) in cuts.iter().enumerate() {
        let a=c.producer as usize;let b=c.consumer as usize;
        let counter=if c.mode==0 {0}else{2};
        let action=if c.mode==0 {1}else{4};
        if c.mode>1 ||
            cuts[..i].iter().any(|old|old.producer==c.producer) ||
            cuts.iter().any(|other|other.consumer==c.producer) ||
            word(q,b,4)&65535!=counter || word(q,b,6)&65535!=counter ||
            (word(q,b,19)|word(q,a,19))&0xc000!=0 || word(q,a,9)&0x10000!=0 ||
            word(q,a,10)&0x10000==0 || (word(q,a,10)>>17)&7!=action ||
            u64::from(word(q,a,12))<<8!=va+b as u64*512 {
            return Err(Error::Invalid);
        }
        launch::acquire_pushbuffer(signal_va+i as u64*RECORD_BYTES as u64,1)?;
        launch::acquire_external_pushbuffer(c.flag,c.value)?;
        if (c.flag<signal_end && signal_va<c.flag+4) ||
            (c.flag<va+count as u64*512 && va<c.flag+4) {return Err(Error::Invalid);}
        let (target, _) = continuation(q, count, va, b)?;
        dma::timestamp_pushbuffer(signal_va+i as u64*RECORD_BYTES as u64+16)?;
        launch::acquire_external_pushbuffer(signal_va+i as u64*RECORD_BYTES as u64+16,1)?;
        launch::pushbuffer(target)?;
    }
    commands(q,count,va,&p[..used],ranks,cuts)?;
    remove_wait_arrivals(&mut p[..used],ranks,cuts,va);
    // Retain the original native completion packet after the added waits.
    p.copy_within(used-5..used,used-5+added);
    let mut at=used-5;
    signals[..cuts.len()*RECORD_BYTES].fill(0);
    for (i,c) in cuts.iter().enumerate() {
        let a=c.producer as usize;let signal=signal_va+i as u64*RECORD_BYTES as u64;
        // QMDv5 timestamp RELEASE1 with SYS ordering records patch start. No original
        // release, counter or consumer descriptor is replaced.
        let control=(word(q,a,9)&0x0000ffff)|0x00090000;
        let high=(word(q,a,25)&!0x1ffffff)|(signal>>32) as u32;
        let edge=word(q,a,10)&!0x10000;
        put(q,a,9,control);
        put(q,a,24,signal as u32);
        put(q,a,25,high);
        put(q,a,26,1);
        put(q,a,27,0);
        put(q,a,10,edge);
        let predecessor=launch::acquire_pushbuffer(signal,1)?;
        let flag=launch::acquire_external_pushbuffer(c.flag,c.value)?;
        let (target, operation) = continuation(q, count, va, c.consumer as usize)?;
        let mut root=launch::pushbuffer(target)?;
        // The wait's own counter never receives a triggering arrival. Carry
        // its outgoing action to its child, including a child's counter join.
        root[7]=operation;
        let end=dma::timestamp_pushbuffer(signal+16)?;
        let end_ready=launch::acquire_external_pushbuffer(signal+16,1)?;
        for packet in [predecessor.as_slice(),flag.as_slice(),end.as_slice(),end_ready.as_slice(),root.as_slice()] {
            p[at..at+packet.len()].copy_from_slice(packet);at+=packet.len();
        }
    }
    Ok(used+added)
}
