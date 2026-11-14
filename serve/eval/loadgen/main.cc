// SPDX-License-Identifier: MIT
// Plan v2 open-loop client. libcurl owns HTTP/chunking; json-c owns SSE JSON.
#include "cpu.h"
#include <curl/curl.h>
#include "../gate.h"
#include <json-c/json.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <iostream>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>
#include <deque>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <time.h>
#include <sstream>
#include <unistd.h>
using J=json_object*;
using NS=uint64_t;
static NS now(){timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return NS(t.tv_sec)*1000000000+t.tv_nsec;}
static J get(J o,const char*k){J v=nullptr;return o&&json_object_object_get_ex(o,k,&v)?v:nullptr;}
static std::string str(J o){return o?json_object_get_string(o):"";}
static int64_t integer(J o){return o?json_object_get_int64(o):0;}
static bool boolean(J o){return o&&json_object_get_boolean(o);}
static void require(bool b,const std::string&s){if(!b)throw std::runtime_error(s);}
static J parse(const std::string&s){J o=json_tokener_parse(s.c_str());require(o,"Invalid JSON");return o;}
static void add(J o,const char*k,const std::string&s){json_object_object_add(o,k,json_object_new_string_len(s.data(),s.size()));}
static void add(J o,const char*k,double n){json_object_object_add(o,k,std::isfinite(n)?json_object_new_double(n):nullptr);}
static void number(J o,const char*k,int64_t n){json_object_object_add(o,k,json_object_new_int64(n));}
static void flag(J o,const char*k,bool b){json_object_object_add(o,k,json_object_new_boolean(b));}
static std::string encode(J o){return json_object_to_json_string_ext(o,JSON_C_TO_STRING_PLAIN);}
static void save(const std::string&path,J o){std::ofstream f(path);require(bool(f),"Cannot write "+path);f<<encode(o)<<'\n';}
static void pin(int cpu){cpu_set_t s;CPU_ZERO(&s);CPU_SET(cpu,&s);require(!pthread_setaffinity_np(pthread_self(),sizeof(s),&s),"CPU affinity failed");}
static double self_cpu(){rusage r;getrusage(RUSAGE_SELF,&r);return r.ru_utime.tv_sec+r.ru_utime.tv_usec/1e6+r.ru_stime.tv_sec+r.ru_stime.tv_usec/1e6;}
static double target_cpu(const std::string&path,const std::vector<int>&pids){
 if(!path.empty()){std::ifstream f(path);std::string key;double value;while(f>>key>>value)if(key=="usage_usec")return value/1e6;throw std::runtime_error("Missing usage_usec: "+path);}
 if(pids.empty())return NAN;
 return modelos_process_cpu(pids);
}
static std::vector<int> ids(J a){std::vector<int> v;if(a&&json_object_is_type(a,json_type_array))for(size_t i=0;i<json_object_array_length(a);i++)v.push_back(integer(json_object_array_get_idx(a,i)));return v;}
struct Case{std::string id,shape,text,reference_text,model_id,url,model,prefix_group;NS arrival=0;unsigned input_tokens=0;std::vector<int> reference;bool has_reference=false,text_gate=false;unsigned budget;};
struct Request{
 Case*c;CURL*easy=nullptr;std::string body,pending,text,error;std::vector<int> tokens;std::vector<NS> events;NS offset,due=0,enqueued=0,dispatched=0,published=0,first=0,last=0,done=0;
 std::deque<Request*>*parse_queue=nullptr;size_t parse_used=0;bool parse_queued=false,network_done=false;
 unsigned output_count=0;bool terminal=false,done_marker=false,known_count=false,token_ids=false,complete=false,exact=false,single_events=true;long http=0;CURLcode code=CURLE_OK;
};
static std::string protocol;
static bool final_text_gate=false;
static void observed(Request&r,unsigned count,NS stamp){
 unsigned added=count>r.output_count?count-r.output_count:0;
 if(added){if(!r.first)r.first=stamp;r.last=stamp;r.events.push_back(stamp);if(added!=1)r.single_events=false;}
 r.output_count=count;r.known_count=true;
}
static void sse(Request&r,const std::string&line){
 if(line.rfind("data:",0))return;
 auto payload=line.substr(5);auto at=payload.find_first_not_of(" \t\r");if(at==std::string::npos)return;payload.erase(0,at);
 if(payload=="[DONE]"){r.done_marker=true;return;}
 J o=json_tokener_parse(payload.c_str());if(!o){r.error="Malformed SSE JSON";return;}NS stamp=now();
 if(get(o,"error")){r.error="Server SSE error";json_object_put(o);return;}
 if(protocol=="sglang"){
  if(J a=get(o,"output_ids")){
   auto next=ids(a);J meta=get(o,"meta_info"),count_value=get(meta,"completion_tokens");
   auto count=count_value?integer(count_value):int64_t(next.size());
   // Retain the latest reported output; intermediate prefixes are observations.
   if(count>=0){
    if(next.size()>=uint64_t(count)){next.resize(count);r.tokens=std::move(next);}
    else if(r.tokens.size()+next.size()==uint64_t(count))r.tokens.insert(r.tokens.end(),next.begin(),next.end());
    else r.tokens=std::move(next);
    r.token_ids=true;observed(r,count,stamp);
   }
  }
  if(J t=get(o,"text"))r.text=str(t);
  J meta=get(o,"meta_info");if(get(meta,"finish_reason"))r.terminal=true;
  if(J count=get(meta,"completion_tokens"))if(integer(count)>=0)observed(r,integer(count),stamp);
 }else{
  J choices=get(o,"choices");
  if(choices&&json_object_array_length(choices)){
   J c=json_object_array_get_idx(choices,0);
   if(J t=get(c,"text"))r.text+=str(t);
   if(J a=get(c,"token_ids")){auto delta=ids(a);r.tokens.insert(r.tokens.end(),delta.begin(),delta.end());r.token_ids=true;observed(r,r.tokens.size(),stamp);}
   if(get(c,"finish_reason"))r.terminal=true;
  }
  // TRT-LLM 1.2.1 suppresses token_ids with detokenization enabled. Continuous
  // usage supplies lengths/timing; final-text differences are reported only.
  J usage=get(o,"usage");if(get(usage,"completion_tokens")&&integer(get(usage,"completion_tokens"))>=0)observed(r,integer(get(usage,"completion_tokens")),stamp);
 }
 json_object_put(o);
}
// libcurl callbacks only copy bytes. Parsing a whole cumulative-ID SSE burst
// here blocked curl_multi_add_handle for >500 us. Bound JSON work between
// dispatch checks; retain the same upstream parser and exact token/text gate.
static void queue_parse(Request&r){if(!r.parse_queued){r.parse_queued=true;r.parse_queue->push_back(&r);}}
static size_t body_callback(char*p,size_t n,size_t m,void*opaque){
 auto&r=*static_cast<Request*>(opaque);size_t bytes=n*m;r.pending.append(p,bytes);
 if(r.pending.size()-r.parse_used>4*1024*1024){r.error="Oversized SSE line";return 0;}
 queue_parse(r);return bytes;
}
static bool parse_one(Request&r){
 size_t end=r.pending.find('\n',r.parse_used);if(end==std::string::npos)return false;
 std::string line=r.pending.substr(r.parse_used,end-r.parse_used);if(!line.empty()&&line.back()=='\r')line.pop_back();sse(r,line);r.parse_used=end+1;return true;
}

struct Worker{
 std::deque<Request*> parsing;
 static constexpr size_t N=65536;CURLM*multi=curl_multi_init();std::vector<Request*> queue=std::vector<Request*>(N);std::atomic<size_t> head{0},tail{0};std::atomic<bool> stop{false};std::thread thread;int cpu;bool spin;std::atomic<size_t>*finished;
 ~Worker(){if(thread.joinable()){stop.store(true);curl_multi_wakeup(multi);thread.join();}if(multi)curl_multi_cleanup(multi);}
 void push(Request*r){r->enqueued=now();auto t=tail.load(std::memory_order_relaxed);require(t-head.load(std::memory_order_acquire)<N,"Dispatch queue full");queue[t%N]=r;tail.store(t+1,std::memory_order_release);curl_multi_wakeup(multi);}
 void run(){pin(cpu);while(!stop.load()){
  auto h=head.load(std::memory_order_relaxed),t=tail.load(std::memory_order_acquire);
  while(h!=t){auto*r=queue[h%N];r->parse_queue=&parsing;r->dispatched=now();auto e=curl_multi_add_handle(multi,r->easy);r->published=now();if(e!=CURLM_OK){r->error=curl_multi_strerror(e);r->done=now();finished->fetch_add(1);}h++;}
  head.store(h,std::memory_order_release);int active=0;curl_multi_perform(multi,&active);
  int left;while(CURLMsg*msg=curl_multi_info_read(multi,&left))if(msg->msg==CURLMSG_DONE){Request*r=nullptr;curl_easy_getinfo(msg->easy_handle,CURLINFO_PRIVATE,&r);r->code=msg->data.result;curl_easy_getinfo(msg->easy_handle,CURLINFO_RESPONSE_CODE,&r->http);r->network_done=true;
   curl_multi_remove_handle(multi,msg->easy_handle);queue_parse(*r);
  }
  NS parse_deadline=now()+50000;
  for(unsigned budget=0;budget<4096&&!parsing.empty()&&now()<parse_deadline;budget++){
   if(head.load(std::memory_order_relaxed)!=tail.load(std::memory_order_acquire))break;
   Request*r=parsing.front();parsing.pop_front();r->parse_queued=false;
   bool progress=parse_one(*r);bool more=r->pending.find('\n',r->parse_used)!=std::string::npos;
   if(more){queue_parse(*r);continue;}
   if(r->network_done){
    r->done=now();r->complete=r->code==CURLE_OK&&r->http==200&&r->known_count&&r->output_count==r->c->budget;
    r->exact=r->complete&&r->c->has_reference&&(r->c->text_gate||r->token_ids)&&modelos_gate_exact(r->c->reference.data(),r->c->reference.size(),r->c->reference_text.data(),r->c->reference_text.size(),r->tokens.data(),r->tokens.size(),r->text.data(),r->text.size(),!r->c->text_gate);finished->fetch_add(1);
   }else if(progress&&r->parse_used){r->pending.erase(0,r->parse_used);r->parse_used=0;}
  }
  if(!spin&&parsing.empty()){int events;curl_multi_poll(multi,nullptr,0,1,&events);}else __asm__ volatile("pause");
 }}
};
static double quantile(std::vector<double> v,double q){if(v.empty())return NAN;std::sort(v.begin(),v.end());return v[std::max<size_t>(1,ceil(q*v.size()))-1];}
static double tpot(const Request&r){return r.output_count<=1?0:double(r.last-r.first)/1e6/(r.output_count-1);}
static J summarize(const std::vector<std::unique_ptr<Request>>&rs,double seconds,double cpu,double client_cpu){
 std::set<std::string> offered_prompts;for(auto&ptr:rs)offered_prompts.insert(ptr->c->text);
 J out=json_object_new_object();std::vector<double> dispatch,producer,owner_queue,add_handle,ttft,tpot_values,latency;size_t complete=0,exact=0,mismatch=0,unavailable=0,coalesced=0,tokens=0;size_t slo[2]={},slo_exact[2]={};
 for(auto&ptr:rs){auto&r=*ptr;dispatch.push_back(double(r.dispatched-r.due)/1e3);producer.push_back(double(r.enqueued-r.due)/1e3);owner_queue.push_back(double(r.dispatched-r.enqueued)/1e3);add_handle.push_back(double(r.published-r.dispatched)/1e3);ttft.push_back(r.first?double(r.first-r.due)/1e6:INFINITY);latency.push_back(double(r.done-r.due)/1e6);
  if(r.complete){complete++;tokens+=r.output_count;tpot_values.push_back(tpot(r));coalesced+=!r.single_events;if(r.exact)exact++;else if(r.c->has_reference&&(r.c->text_gate||r.token_ids))mismatch++;else unavailable++;
   for(int i=0;i<2;i++)if(double(r.first-r.due)/1e6<=(i?2000:500)&&tpot(r)<=(i?100:30)){slo[i]++;slo_exact[i]+=r.exact;}
  }
 }
 number(out,"corpus_unique_prompts",offered_prompts.size());number(out,"corpus_reused_requests",rs.size()-offered_prompts.size());add(out,"corpus_sampling","fixed seeded shuffle, cyclic reuse when exhausted; request arrival RNG unchanged");
 number(out,"requests",rs.size());number(out,"complete",complete);number(out,"failed_or_short",rs.size()-complete);number(out,"exact_streams",exact);number(out,"mismatched_complete_streams",mismatch);number(out,"exact_gate_unavailable",unavailable);number(out,"coalesced_token_streams",coalesced);flag(out,"per_token_sse_qualified",coalesced==0);number(out,"complete_output_tokens",tokens);add(out,"arrival_window_s",seconds);
 add(out,"exact_gate",final_text_gate?"final_text":"token_ids_and_text");add(out,"dispatch_p999_us",quantile(dispatch,.999));flag(out,"dispatch_qualified",quantile(dispatch,.999)<100);add(out,"mismatch_rate_complete",complete&&!unavailable?double(mismatch)/complete:NAN);add(out,"mismatch_rate_offered",unavailable?NAN:double(mismatch)/rs.size());
 add(out,"producer_p999_us",quantile(producer,.999));add(out,"owner_queue_p999_us",quantile(owner_queue,.999));add(out,"add_handle_p999_us",quantile(add_handle,.999));
 for(auto spec:std::vector<std::pair<const char*,std::vector<double>*>>{{"ttft",&ttft},{"tpot",&tpot_values},{"complete_latency",&latency}}){std::string name=spec.first;add(out,(name+"_p50_ms").c_str(),quantile(*spec.second,.5));add(out,(name+"_p99_ms").c_str(),quantile(*spec.second,.99));if(rs.size()>=20000&&spec.second->size()>=20000)add(out,(name+"_p999_ms").c_str(),quantile(*spec.second,.999));}
 for(int i=0;i<2;i++){J v=json_object_new_object();add(v,"goodput_rps_without_exact",slo[i]/seconds);add(v,"goodput_rps_with_exact",unavailable?NAN:slo_exact[i]/seconds);add(v,"fraction_slo_without_exact",double(slo[i])/rs.size());add(v,"fraction_slo_with_exact",unavailable?NAN:double(slo_exact[i])/rs.size());flag(v,"rate_meets_99pct_without_exact",slo[i]>=.99*rs.size());json_object_object_add(v,"rate_meets_99pct_with_exact",unavailable?nullptr:json_object_new_boolean(slo_exact[i]>=.99*rs.size()));json_object_object_add(out,i?"server_slo":"interactive_slo",v);}
 /* Per logical model, because "how many models meet one SLO" cannot be read from a total: each model needs its
  * own due->first and end quantiles over the requests actually routed to it, plus its own completion fraction.
  * A model with no traffic contributes no row, so an idle model never looks like a meeting one. */
 {
  std::map<std::string,std::vector<double>> by_ttft,by_end;std::map<std::string,int> by_req,by_ok,by_slo,by_slo_tight;
  for(auto&ptr:rs){auto&r=*ptr;const std::string&m=r.c->model_id;by_req[m]++;if(r.complete)by_ok[m]++;
   if(r.first)by_ttft[m].push_back(double(r.first-r.due)/1e6);
   if(r.complete)by_end[m].push_back(double(r.done-r.due)/1e6);
   // The same rule the whole-run `interactive_slo` uses (line 146), applied per model: a count of models
   // that meet one SLO cannot be read off a run total, and a model's p99 can hide its tail behind others'.
   if(r.complete&&double(r.first-r.due)/1e6<=500&&tpot(r)<=30)by_slo[m]++;
   /* A capacity search raises the model count until the SLO fails, and the answer depends on WHICH SLO: a
    * 100 ms first token admits fewer models than a 500 ms one. Both are reported per model, so the count of
    * models held at each threshold is read from one run rather than two. */
   if(r.complete&&double(r.first-r.due)/1e6<=100&&tpot(r)<=30)by_slo_tight[m]++;}
  J models=json_object_new_array();for(auto&kv:by_req){J row=json_object_new_object();add(row,"model_id",kv.first.c_str());
   number(row,"requests",kv.second);number(row,"complete",by_ok[kv.first]);
   add(row,"fraction_complete",kv.second?double(by_ok[kv.first])/kv.second:NAN);
   add(row,"due_to_first_p50_ms",quantile(by_ttft[kv.first],.5));add(row,"due_to_first_p99_ms",quantile(by_ttft[kv.first],.99));
   add(row,"due_to_end_p50_ms",quantile(by_end[kv.first],.5));add(row,"due_to_end_p99_ms",quantile(by_end[kv.first],.99));
   number(row,"slo_requests",by_slo[kv.first]);add(row,"fraction_slo",kv.second?double(by_slo[kv.first])/kv.second:NAN);
   flag(row,"meets_interactive_slo",by_slo[kv.first]>=.99*kv.second);
   number(row,"slo_requests_100ms",by_slo_tight[kv.first]);add(row,"fraction_slo_100ms",kv.second?double(by_slo_tight[kv.first])/kv.second:NAN);
   flag(row,"meets_slo_100ms",by_slo_tight[kv.first]>=.99*kv.second);
   json_object_array_add(models,row);}
  json_object_object_add(out,"models",models);
 }
 add(out,"guest_host_cpu_seconds",cpu);add(out,"guest_host_cpu_seconds_per_1000_output_tokens",tokens?cpu*1000/tokens:NAN);add(out,"generator_cpu_seconds",client_cpu);number(out,"cpu_accounting_version",2);add(out,"cpu_boundary","accounting-v2: cgroup usage_usec or unique Tgid thread-group utime+stime; entire arrival window plus response drain; excludes generator; null without target counters");return out;
}
int main(int argc,char**argv){try{
 require(argc==2,"usage: loadgen CONFIG.json");std::ifstream input(argv[1]);require(bool(input),"Config missing");std::string buf((std::istreambuf_iterator<char>(input)),{});J cfg=parse(buf);
 std::string engine=str(get(cfg,"engine")),url=str(get(cfg,"url")),model=str(get(cfg,"model")),shape=str(get(cfg,"shape"));protocol=str(get(cfg,"protocol"));final_text_gate=engine=="trtllm";require(protocol=="sglang"||protocol=="openai","protocol must be sglang or openai");require(url.rfind("http://",0)==0,"Use direct HTTP/TCP, no proxy or TLS");require(!engine.empty()&&!model.empty(),"engine and model are required");
 std::string reference_engine=get(cfg,"reference_engine")?str(get(cfg,"reference_engine")):engine;
 bool replay=get(cfg,"replay");bool smoke=boolean(get(cfg,"replay_smoke"));require(!smoke||replay,"replay_smoke requires replay");
 double time_scale=get(cfg,"replay_time_scale")?json_object_get_double(get(cfg,"replay_time_scale")):1;require(std::isfinite(time_scale)&&time_scale>0,"Positive finite replay_time_scale required");
 double rate=json_object_get_double(get(cfg,"rate")),duration=json_object_get_double(get(cfg,"duration_s"));require(replay||(rate>0&&duration>0),"Positive rate/duration required");int dispatch_cpu=get(cfg,"dispatch_cpu")?integer(get(cfg,"dispatch_cpu")):20;bool fixture=boolean(get(cfg,"unit_fixture"));require(!fixture||boolean(get(cfg,"diagnostic")),"Unit affinity requires diagnostic=true");require(fixture||(dispatch_cpu>=20&&dispatch_cpu<=23),"Dispatch core outside plan");
 std::vector<int> cpus=get(cfg,"io_cpus")?ids(get(cfg,"io_cpus")):std::vector<int>{21,22};require(!cpus.empty(),"I/O cores missing");std::set<int> pins{dispatch_cpu};for(int cpu:cpus)require(fixture||((cpu>=20&&cpu<=23)&&pins.insert(cpu).second),"I/O affinity must use distinct plan host cores");
 std::vector<Case> cases;std::ifstream corpus(str(get(cfg,replay?"replay":"corpus")));require(bool(corpus),"Corpus missing");while(std::getline(corpus,buf)){if(buf.empty())continue;J row=parse(buf);Case c;c.id=str(get(row,"case_id"));c.shape=str(get(row,"shape"));c.text=str(get(row,"text"));require(!c.id.empty()&&!c.text.empty(),"case_id and text required");auto slash=c.shape.find('/');require(slash!=std::string::npos,"Bad shape");c.budget=std::stoul(c.shape.substr(slash+1));require(c.budget>0,"Zero output budget");
  if(replay){require(get(row,"arrival_ns")&&json_object_is_type(get(row,"arrival_ns"),json_type_int)&&integer(get(row,"arrival_ns"))>=0,"Nonnegative integer arrival_ns required");c.arrival=integer(get(row,"arrival_ns"));c.model_id=str(get(row,"model_id"));c.prefix_group=str(get(row,"prefix_group"));c.input_tokens=integer(get(row,"input_tokens"));require(!c.model_id.empty()&&c.input_tokens>0&&integer(get(row,"output_tokens"))==c.budget&&c.shape==std::to_string(c.input_tokens)+"/"+std::to_string(c.budget),"Replay model_id and consistent positive token lengths required");require(cases.empty()||c.arrival>=cases.back().arrival,"Replay arrivals must retain file order (ties allowed)");}

  J ref=get(get(row,"references"),reference_engine.c_str());if(ref){c.reference=ids(get(ref,"output_ids"));c.reference_text=str(get(ref,"output_text"));c.text_gate=final_text_gate;c.has_reference=get(ref,"output_text")&&(c.text_gate||c.reference.size()==c.budget);}
  cases.push_back(std::move(c));json_object_put(row);
 }
 std::mt19937_64 rng(integer(get(cfg,"seed")));std::vector<std::vector<size_t>> groups(4);std::vector<std::string> shapes={"128/128","64/1","512/1","1024/1"};for(size_t i=0;i<cases.size();i++)for(unsigned k=0;k<4;k++)if(cases[i].shape==shapes[k])groups[k].push_back(i);for(auto&g:groups)std::shuffle(g.begin(),g.end(),rng);size_t cursor[4]={};
 require(!cases.empty(),"Empty corpus/replay");
 std::set<std::string> logical_models;
 if(replay)for(auto&c:cases)logical_models.insert(c.model_id);
 J model_map=get(cfg,"model_map");std::set<std::string> instances;
 for(auto&id:logical_models){
  J route=get(model_map,id.c_str());require(logical_models.size()==1||route,"Multiple logical models require explicit model_map to separately activated instances");
  std::string endpoint=route?str(get(route,"url")):url;std::string target=route?str(get(route,"model")):model;
  require(endpoint.rfind("http://",0)==0&&!target.empty(),"Each model_map route requires direct HTTP url and model");
  std::string instance=protocol=="sglang"?endpoint:endpoint+"\n"+target;
  require(instances.insert(instance).second,"Distinct logical models must not collapse onto the same worker instance");
  for(auto&c:cases)if(c.model_id==id){c.url=endpoint;c.model=target;}
 }
 if(replay){long double last=cases.back().arrival*time_scale;require(last<INT64_MAX,"Replay offsets overflow nanoseconds");duration=(static_cast<NS>(std::llround(last))+1)/1e9;}
 std::exponential_distribution<double> gap(replay?1:rate);std::discrete_distribution<unsigned> mixed{.64,.12,.12,.12};std::vector<std::unique_ptr<Request>> requests;double offset=0;
 curl_global_init(CURL_GLOBAL_ALL);curl_slist*headers=nullptr;headers=curl_slist_append(headers,"Content-Type: application/json");headers=curl_slist_append(headers,"Accept: text/event-stream");
 size_t replay_index=0;
 while(replay?replay_index<cases.size():(offset+=gap(rng))<duration){
  auto r=std::make_unique<Request>();
  if(replay){r->c=&cases[replay_index++];r->offset=std::llround(r->c->arrival*time_scale);}
  else{unsigned k=shape=="mixed"?mixed(rng):0;require(shape=="mixed"||shape=="128/128","Plan open-loop shape must be 128/128 or mixed");require(!groups[k].empty(),"Corpus has no prompts for requested shape");r->c=&cases[groups[k][cursor[k]++%groups[k].size()]];r->offset=offset*1e9;}
  r->tokens.reserve(r->c->budget);r->events.reserve(r->c->budget);
  J body=json_object_new_object();flag(body,"stream",true);if(protocol=="sglang"){if(engine=="modelos"&&(replay?r->c->model:model)!="perf")add(body,"model",replay?r->c->model:model);add(body,"text",r->c->text);J p=json_object_new_object();number(p,"temperature",0);number(p,"max_new_tokens",r->c->budget);number(p,"stream_interval",1);flag(p,"ignore_eos",true);json_object_object_add(body,"sampling_params",p);}else{add(body,"model",replay?r->c->model:model);add(body,"prompt",r->c->text);number(body,"temperature",0);number(body,"max_tokens",r->c->budget);flag(body,"ignore_eos",true);if(engine!="trtllm"){flag(body,"return_token_ids",true);number(body,"stream_interval",1);}else flag(body,"detokenize",true);J opts=json_object_new_object();flag(opts,"include_usage",true);flag(opts,"continuous_usage_stats",true);json_object_object_add(body,"stream_options",opts);}
  r->body=encode(body);json_object_put(body);r->easy=curl_easy_init();require(r->easy,"curl easy init");curl_easy_setopt(r->easy,CURLOPT_URL,replay?r->c->url.c_str():url.c_str());curl_easy_setopt(r->easy,CURLOPT_HTTPHEADER,headers);curl_easy_setopt(r->easy,CURLOPT_POSTFIELDS,r->body.data());curl_easy_setopt(r->easy,CURLOPT_POSTFIELDSIZE_LARGE,curl_off_t(r->body.size()));curl_easy_setopt(r->easy,CURLOPT_PROXY,"");curl_easy_setopt(r->easy,CURLOPT_NOSIGNAL,1L);curl_easy_setopt(r->easy,CURLOPT_TCP_NODELAY,1L);curl_easy_setopt(r->easy,CURLOPT_HTTP_VERSION,CURL_HTTP_VERSION_1_1);curl_easy_setopt(r->easy,CURLOPT_TIMEOUT_MS,get(cfg,"timeout_ms")?long(integer(get(cfg,"timeout_ms"))):30000L);curl_easy_setopt(r->easy,CURLOPT_WRITEFUNCTION,body_callback);curl_easy_setopt(r->easy,CURLOPT_WRITEDATA,r.get());curl_easy_setopt(r->easy,CURLOPT_PRIVATE,r.get());requests.push_back(std::move(r));
 }
 require(!requests.empty(),"Empty arrival trace");std::atomic<size_t> finished{0};std::vector<std::unique_ptr<Worker>> workers;for(int cpu:cpus){auto w=std::make_unique<Worker>();w->cpu=cpu;w->finished=&finished;w->spin=!get(cfg,"io_spin")||boolean(get(cfg,"io_spin"));Worker*p=w.get();w->thread=std::thread([p]{p->run();});workers.push_back(std::move(w));}
 pin(dispatch_cpu);NS base=now()+200000000;for(auto&r:requests)r->due=base+r->offset;
 auto wait_until=[](NS due){while(now()<due)__asm__ volatile("pause");};wait_until(base);std::string cpu_path=str(get(cfg,"cpu_stat"));auto cpu_pids=ids(get(cfg,"qemu_pids"));double before=target_cpu(cpu_path,cpu_pids),client_before=self_cpu();
 for(size_t i=0;i<requests.size();i++){wait_until(requests[i]->due);workers[i%workers.size()]->push(requests[i].get());}
 while(finished.load()!=requests.size())std::this_thread::sleep_for(std::chrono::milliseconds(1));
 double after=target_cpu(cpu_path,cpu_pids),client_after=self_cpu();for(auto&w:workers)w->stop.store(true);for(auto&w:workers){curl_multi_wakeup(w->multi);w->thread.join();curl_multi_cleanup(w->multi);w->multi=nullptr;}
 J summary=summarize(requests,duration,after-before,client_after-client_before);json_object_object_add(summary,"config",json_object_get(cfg));add(summary,"arrival_mode",replay?"replay":"poisson");add(summary,"replay_time_scale",time_scale);flag(summary,"smoke_only",smoke);if(smoke){flag(summary,"observed_dispatch_under_100us",boolean(get(summary,"dispatch_qualified")));flag(summary,"dispatch_qualified",false);for(auto name:{"interactive_slo","server_slo"}){J v=get(summary,name);json_object_object_add(v,"rate_meets_99pct_without_exact",nullptr);json_object_object_add(v,"rate_meets_99pct_with_exact",nullptr);}}add(summary,"boundary",replay?"compiled recorded-arrival text HTTP/SSE TCP; arbitrary per-row lengths/model identity; reference preparation and warmup excluded":"compiled Poisson text HTTP/SSE TCP; server tokenization/detokenization; warm engine; cold restore excluded; TPOT=(last token-first token)/(output tokens-1); failed/short streams never goodput");add(summary,"dispatch_boundary","scheduled arrival to curl_multi_add_handle on pinned I/O core, including cross-core queue delay; milliseconds of network connect/receive remain in TTFT");flag(summary,"plan_affinity_qualified",!fixture);flag(summary,"diagnostic",fixture||!get(cfg,"launcher_manifest")||boolean(get(cfg,"diagnostic")));save(str(get(cfg,"output")),summary);
 if(J raw=get(cfg,"raw_output")){std::ofstream f(str(raw));size_t ordinal=0;for(auto&ptr:requests){auto&r=*ptr;J row=json_object_new_object();number(row,"request_index",ordinal++);add(row,"case_id",r.c->id);add(row,"shape",r.c->shape);add(row,"model_id",r.c->model_id);add(row,"prefix_group",r.c->prefix_group);number(row,"input_tokens",r.c->input_tokens);number(row,"arrival_ns",r.c->arrival);number(row,"due_offset_ns",r.offset);number(row,"done_offset_ns",r.done-base);number(row,"first_token_monotonic_ns",r.first);add(row,"dispatch_us",double(r.dispatched-r.due)/1e3);add(row,"ttft_ms",r.first?double(r.first-r.due)/1e6:NAN);add(row,"tpot_ms",r.complete?tpot(r):NAN);number(row,"output_tokens",r.output_count);number(row,"http_status",r.http);number(row,"curl_code",r.code);flag(row,"complete",r.complete);flag(row,"exact",r.exact);flag(row,"token_ids_available",r.token_ids);add(row,"error",r.error);if(boolean(get(cfg,"capture_reference"))&&r.complete){add(row,"output_text",r.text);if(r.token_ids){J a=json_object_new_array();for(int token:r.tokens)json_object_array_add(a,json_object_new_int(token));json_object_object_add(row,"output_ids",a);}}f<<encode(row)<<'\n';json_object_put(row);}}
 std::cout<<encode(summary)<<'\n';for(auto&r:requests)curl_easy_cleanup(r->easy);curl_slist_free_all(headers);json_object_put(summary);json_object_put(cfg);curl_global_cleanup();return 0;
 }catch(const std::exception&e){std::cerr<<"LOADGEN_ERROR "<<e.what()<<'\n';return 1;}}
