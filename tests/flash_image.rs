// SPDX-License-Identifier: MIT
//! Host decoder of the actual borrowed Image/model API. No C fixture, code
//! generation, GPU work or model payload copy is involved.
use modelos_core::image;
use modelos_models::flash;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};
fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 32 => {
                use std::fmt::Write;
                write!(&mut out, "\\u{:04x}", c as u32).unwrap();
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn prompt(p: &flash::Prompt<'_>) -> Result<String, modelos_core::Error> {
    let w = p.weights();
    let g = w.geometry()?;
    let state = w.state()?;
    let r = state.rotary;
    let mut names = Vec::new();
    for i in 0..p.kernels() {
        names.push(match p.kernel(i)? {
            Some(e) => quote(e.name),
            None => "null".into(),
        });
    }
    let mut sizes = Vec::new();
    let mut prefix = Vec::new();
    for i in 0..p.modules() {
        let m = p.module(i)?;
        sizes.push(m.len().to_string());
        prefix.push(quote(&hex(&m[..m.len().min(8)])));
    }
    let source = if w.sources() != 0 {
        hex(&w.source(0)?.key)
    } else {
        String::new()
    };
    let draft = if let Some(options) = w.draft_options() {
        let mut tensors = Vec::new();
        for role in 0..10 {
            let t = w.draft_tensor(role)?;
            tensors.push(format!(
                "[{},{},{},{},{}]",
                t.data, t.native, t.ne0, t.ne1, t.kind
            ));
        }
        format!(
            "{{\"hidden_per_stream\":{},\"rotate_cache\":{},\"tensors\":[{}]}}",
            options.hidden_per_stream,
            options.rotate_cache,
            tensors.join(",")
        )
    } else {
        "null".into()
    };
    let native = if let Some(device) = p.native_mmvq_device_class() {
        let mut rows = Vec::new();
        for index in 0..p.native_mmvq_rows() {
            let row = p.native_mmvq(index)?;
            let selected = p.native_mmvq_for(row.kind, row.columns, row.outputs)?;
            rows.push(format!(
                "[{},{},{},{}]",
                row.kind,
                row.columns,
                row.outputs,
                selected.ok_or(modelos_core::Error::Invalid)?
            ));
        }
        format!(
            "{{\"device_class\":{},\"rows\":[{}]}}",
            device,
            rows.join(",")
        )
    } else {
        "null".into()
    };
    Ok(format!("{{\"chunk\":{},\"modules\":{},\"kernels\":{},\"layers\":{},\"hidden\":{},\"names\":[{}],\"module_bytes\":[{}],\"module_prefix\":[{}],\"source\":{},\"first_tensor\":{},\"global_columns\":{},\"draft\":{},\"native_mmvq\":{},\"rotary_table_bytes\":{},\"state\":{{\"gdn_conv_offset\":{},\"ple_conv\":{},\"rotary\":{{\"theta_scale\":{},\"freq_scale\":{},\"corr_low\":{},\"corr_high\":{},\"ext_factor\":{},\"attn_factor\":{},\"max_pos\":{},\"mrope\":{},\"cos\":{},\"sin\":{}}}}}}}",
        p.chunk(),p.modules(),p.kernels(),g.layers,g.n,names.join(","),sizes.join(","),prefix.join(","),quote(&source),
        w.tensor(0,0)?.data,w.global(0)?.ne1,draft,native,w.rotary_table().map_or(0,|t|t.len()),state.gdn_conv_offset,state.ple_conv,
        r.theta_scale,r.freq_scale,r.corr_low,r.corr_high,r.ext_factor,r.attn_factor,r.max_pos,r.mrope,r.cos,r.sin))
}
fn decode() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("mode")?;
    let path = args.next().ok_or("Image")?;
    if mode == "--policy" {
        let bytes = std::fs::read(path)?;
        let object = modelos_core::engine::policy::loaded::Policy::new(&bytes)
            .map_err(|_| "invalid policy object")?;
        println!(
            "{{\"version\":{},\"mapped_bytes\":{}}}",
            object.version(),
            object.bytes()
        );
        return Ok(());
    }
    if mode == "--live" {
        let bytes = std::fs::read(path)?;
        let live = flash::Live::parse(&bytes).map_err(|_| "invalid live")?;
        println!("{{\"declaration\":{},\"rows\":{},\"slots\":{},\"drafts\":{},\"context\":{},\"window_cells\":{},\"input\":{},\"port_addresses\":{}}}",
            live.is_declaration(),live.max_tokens,live.slots.count,live.draft.max_drafts,live.draft.context,
            live.window_cells(&bytes).map_err(|_| "window")?,live.draft_input(&bytes).map_err(|_| "input")?.is_some(),
            live.roles.iter().filter(|r|r.va!=0).count());
        return Ok(());
    }
    if mode == "--experts" {
        let bytes = std::fs::read(path)?;
        let experts = flash::Experts::parse(&bytes).map_err(|_| "invalid experts")?;
        let mut formats = Vec::new();
        let mut preferred = Vec::new();
        let mut empty = 0usize;
        for layer in 0..experts.layers() {
            let f = experts.format(layer).map_err(|_| "invalid Expert format")?;
            formats.push(format!(
                "[{},{},{},{},{},{},{},{},{},{},{},{},{},0]",
                f.n,
                f.ff,
                f.gu_type,
                f.down_type,
                f.gu_row,
                f.down_row,
                f.up,
                f.down,
                f.tail,
                f.bytes,
                f.act,
                f.hidden,
                f.hadamard
            ));
            for expert in 0..experts.experts() {
                let row = experts
                    .initial(layer, expert)
                    .map_err(|_| "invalid Expert initializer")?;
                if row.flags == 0 {
                    empty += 1;
                }
                preferred.push(row.preferred.to_string());
            }
        }
        println!("{{\"layers\":{},\"experts\":{},\"disk_initialization\":{},\"empty\":{},\"formats\":[{}],\"preferred\":[{}]}}",
            experts.layers(),experts.experts(),experts.disk_initialization(),empty,formats.join(","),preferred.join(","));
        return Ok(());
    }
    if mode == "--prompt" {
        let bytes = std::fs::read(path)?;
        let p = flash::Prompt::parse(&bytes).map_err(|_| "invalid prompt")?;
        println!("{}", prompt(&p).map_err(|_| "invalid table")?);
        return Ok(());
    }
    if mode == "--initializer" {
        return model(&std::fs::read(path)?);
    }
    if mode != "--parts" && mode != "--loads" {
        return Err("mode".into());
    }
    let mut file = File::open(path)?;
    let capacity = file.metadata()?.len();
    let mut header = [0u8; 512];
    file.read_exact(&mut header)?;
    let u64at = |at| u64::from_le_bytes(header[at..at + 8].try_into().unwrap());
    let at = u64at(48);
    let bytes = u64at(56);
    if &header[..8] != b"MOSFLC01"
        || u32::from_le_bytes(header[8..12].try_into().unwrap()) != 2
        || u64at(16) != capacity
        || at > capacity
        || bytes > capacity - at
    {
        return Err("invalid parts".into());
    }
    let mut input = vec![0; usize::try_from(bytes)?];
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(&mut input)?;
    if mode == "--loads" {
        use image::{BootSegment, ImageLoads, LoadBank, ModelSource};
        let directory = image::Directory::parse(&input).map_err(|_| "invalid directory")?;
        // Fixture device identities, as in flash_program's common loader test.
        // This only plans retained extents: no disk/device work is submitted.
        let programs = BootSegment {
            kind: 7,
            device: 17,
            physical: 0,
            bytes: u64at(40),
            sector: u64at(32) / 512,
            crc: u32::from_le_bytes(header[64..68].try_into().unwrap()),
            source_device: 0,
        };
        let initializer = BootSegment {
            kind: 8,
            device: 17,
            physical: 0,
            bytes,
            sector: at / 512,
            crc: u32::from_le_bytes(header[68..72].try_into().unwrap()),
            source_device: 11,
        };
        let source = ModelSource::Graph {
            programs,
            initializer,
            source_device: 11,
        };
        let loads = ImageLoads::new(source, &directory, capacity, u64at(24))
            .map_err(|_| "invalid load plan")?;
        let mut counts = [0u32; 3];
        for index in 0..loads.load_count() {
            let load = loads.load(index).map_err(|_| "invalid load")?;
            counts[match load.bank {
                LoadBank::Program(_) => 0,
                LoadBank::Tensor(_) => 1,
                LoadBank::Control(_) => 2,
            }] += 1;
        }
        let local_window = directory.graphs.context().map_or(0, |c| c.local_window);
        println!("{{\"templates\":{},\"program_banks\":{},\"program_bytes\":{},\"loads\":[{},{},{}],\"local_window\":{}}}",
            directory.graphs.count(), directory.program_banks(), directory.program_bytes(),
            counts[0],counts[1],counts[2],local_window);
        return Ok(());
    }
    model(&input)
}
fn model(input: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
    use modelos_core::model::Factory as _;
    let model = flash::Model::parse(input).map_err(|_| "invalid Flash Image")?;
    let image = model.image();
    let g = model.prompt().weights().geometry().map_err(|_| "weights")?;
    for i in 0..image.graphs.count() {
        let t = image.graphs.get(i).map_err(|_| "template")?;
        for j in 0..t.qmds() {
            t.qmd(j).map_err(|_| "qmd")?;
            t.rank(j).map_err(|_| "rank")?;
        }
        for j in 0..t.pushes() {
            t.push(j).map_err(|_| "push")?;
            t.fence_of(j).map_err(|_| "fence")?;
        }
        for j in 0..t.waits() {
            t.wait(j).map_err(|_| "wait")?;
        }
        assert!(t.qmd(t.qmds()).is_err());
        assert!(t.push(t.pushes()).is_err());
    }
    assert!(image.graphs.get(image.graphs.count()).is_err());
    for group in [&image.tensors, image.controls()] {
        for i in 0..group.spans() {
            group.initialization(i).map_err(|_| "initialization")?;
        }
        assert!(group.initialization(group.spans()).is_err());
    }
    let mut expert_source_parts = 0usize;
    if model.experts().disk_initialization() {
        for layer in 0..model.experts().layers() {
            for expert in [0, model.experts().experts() - 1] {
                expert_source_parts += model
                    .expert_parts(layer, expert)
                    .map_err(|_| "native Expert source parts")?
                    .len();
            }
        }
    }
    let factory = &modelos_models::activation::FACTORY;
    let context_layout = factory.graph_layout(image).map_err(|_| "factory layout")?;
    assert_eq!(
        context_layout,
        std::alloc::Layout::new::<modelos_models::activation::FlashContext<'_>>()
    );
    let mut context = Box::<modelos_models::activation::FlashContext<'_>>::new_uninit();
    let bound = unsafe {
        // The factory initializes this exact exclusive type. No device,
        // assignment or binding reader has used it before returning facts.
        factory
            .bind_graph(
                image,
                std::slice::from_raw_parts_mut(context.as_mut_ptr().cast(), context_layout.size()),
            )
            .map_err(|_| "factory binding")?
    };
    let facts = bound.facts();
    let binding_count = bound
        .kernel_bindings(None)
        .map_err(|_| "kernel binding count")?;
    let empty = image::KernelBinding {
        bank: 0,
        offset: 0,
        bytes: 0,
        function_only: false,
        symbol: b"",
    };
    let mut bindings = vec![empty; binding_count];
    assert_eq!(
        bound
            .kernel_bindings(Some(&mut bindings))
            .map_err(|_| "kernel bindings")?,
        binding_count
    );
    let programs: Vec<_> = bindings.iter().map(|binding| binding.program()).collect();
    assert_eq!(programs.len(), binding_count);
    let state_layout = bound.state_layout().map_err(|_| "state layout")?;
    let cache_slots = bound.cache().map_or(0, |cache| cache.slots);
    let driver_windows = bound.driver_windows().is_some();
    assert_eq!(
        (facts.layers, facts.batch),
        (g.layers, model.live().slots.count)
    );
    drop(unsafe { context.assume_init() });
    println!("{{\"layers\":{},\"hidden\":{},\"experts\":{},\"slots\":{},\"templates\":{},\"program_banks\":{},\"tensor_banks\":{},\"control_banks\":{},\"state_bytes\":{},\"state_device_bytes\":{},\"state_metadata_bytes\":{},\"factory_context_bytes\":{},\"cache_slots\":{},\"expert_source_parts\":{},\"kernel_bindings\":{},\"driver_windows\":{},\"context\":{},\"state_tokens\":{},\"draft_context\":{},\"rotary_context\":{},\"draft_appends\":{},\"prompt\":{}}}",
        g.layers,g.n,g.experts,model.live().slots.count,image.graphs.count(),image.program_banks(),image.tensors.banks(),image.controls().banks(),
        image.part(image::Part::State).map_err(|_|"state")?.map_or(0,|s|s.len()),state_layout.kv_bytes,state_layout.metadata_bytes,context_layout.size(),cache_slots,expert_source_parts,binding_count,driver_windows,
        image.description().context,state_layout.kv_tokens,model.live().draft.context,model.prompt().weights().state().map_err(|_|"weight state")?.rotary.max_pos,
        model.live().draft_appends(image.part(image::Part::Live)?.ok_or("missing live")?).map_err(|_|"draft appends")?.count(),prompt(model.prompt()).map_err(|_|"prompt")?);
    Ok(())
}
fn main() {
    if let Err(e) = decode() {
        eprintln!("{e}");
        std::process::exit(2);
    }
}
