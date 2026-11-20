# SPDX-License-Identifier: MIT
"""Idle pressure reclamation through the existing boot guest and control ports.

Copies use the guest's enumerated source. This client never parks or unloads
an Instance; only real memory demand may do that. Every request stays raw.
"""
import http.client
import json
import time
from eval.native_request import run as request
from eval.native_placement import completed, retain_before
from eval.result import save


def run(vm, job, config, before, deadline):
    result=dict(pass_=False,before=before,controls=[],copies=[],
        boundary='One original boot, runtime Image copies beyond VRAM; no explicit park/unload. '
                 'Actual owner pressure park and RAM retirement plus served copies and original '
                 'Instance reload are functional evidence. No throughput or numerical qualification.')
    result['before_files']=retain_before(job)
    connection=http.client.HTTPConnection(vm.host,8000,timeout=max(1,deadline-time.monotonic()))

    def control(method,path):
        connection.request(method,path,headers={'Content-Length':'0'})
        response=connection.getresponse();raw=response.read();value=json.loads(raw)
        result['controls'].append(dict(method=method,path=path,status=response.status,response=value))
        if response.status!=200 or value.get('accepted') is False:
            raise RuntimeError('Pressure control refused: '+str(value))
        return value

    def until(path,key,wanted):
        while time.monotonic()<deadline:
            value=control('GET',path)
            if value[key]==wanted:return value
            if value[key] in ('failed',4):raise RuntimeError('Pressure placement failed: '+str(value))
            if vm.poll() is not None:raise RuntimeError('Guest exited during pressure placement')
            time.sleep(.05)
        raise TimeoutError('Pressure placement exceeded the original boot deadline')

    def serve(instance,directory):
        directory.mkdir();(directory/'guest').symlink_to((job/'guest').resolve(),target_is_directory=True)
        selected=dict(config,target=dict(instance=instance,image_key=config['image_key']),
                      endpoint='/generate/'+str(instance))
        row=request(vm,directory,selected,deadline)
        if not completed(row):raise RuntimeError('Pressure request did not complete: '+str(instance))
        return row

    try:
        if not completed(before):raise RuntimeError('No completed original request before pressure')
        sources=control('GET','/modelos/control/native-images')['native_sources']
        result['sources']=sources
        selected=[row for row in sources if row['device']==config['pressure_source_device']]
        if len(selected)!=1:raise ValueError('Pressure Image device has no unique enumerated source')
        source=selected[0]['source']
        for number in range(config['pressure_copies']):
            row={};result['copies'].append(row)
            row['accepted']=control('POST','/modelos/control/copies/post/'+str(source))
            row['ready']=until('/modelos/control/loads/'+str(row['accepted']['operation']),'state','ready')
            instance=row['ready']['instance']
            models=control('GET','/modelos/control/stats')['models']
            row['bound']=next(model for model in models if model['instance']==instance)
            if row['bound']['image']!=config['image_key'] or row['bound']['state']!='ready':
                raise RuntimeError('Copy bound a different Image or has not activated')
            row['request']=serve(instance,job/('pressure-copy-%02d'%number))
        identity=config['target']['instance']
        result['before_reload']=control('GET','/modelos/control/state/'+str(identity))
        if result['before_reload']['state']!=1:
            result['load']=control('POST','/modelos/control/load/'+str(identity))
        result['ready_again']=until('/modelos/control/state/'+str(identity),'state',1)
        result['after']=serve(identity,job/'pressure-reloaded')
        result['models_after']=control('GET','/modelos/control/stats')['models']
        log=(job/'guest/eval-boot.log').read_text(errors='replace').splitlines()
        result['pressure_parks']=[line for line in log if 'ROLE_IMAGE parked ' in line and 'pressure=0000000000000001' in line]
        result['ram_evictions']=[line for line in log if 'ROLE_IMAGE ram_evicted ' in line]
        result['pass_']=bool(result['pressure_parks'] and result['ram_evictions'])
        if not result['pass_']:result['error']='Requests finished but no actual pressure park/RAM retirement receipt'
    except Exception as error:
        result['error']=repr(error)
    finally:
        connection.close();save(job/'native-pressure.json',result);save(job/'native-placement.json',result)
    return result
