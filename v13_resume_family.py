"""Immutable mixed-width continuation of original v13 continuous neural windows."""
import hashlib,json,shutil
from pathlib import Path
import torch
import v13_parametric_verified as c

REVISION='v13_mixed_width_resume_v1'


def load_family(ph, path):
    path=Path(path);ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck.get('parameter_domain'):
        from v13_churkin_domain import Physics,Domain
        domain=Domain()
        if ck['parameter_domain']['sha256']!=domain.digest:raise ValueError('Parameter domain mismatch')
        if not isinstance(ph,Physics):
            restricted=Physics(Path(__file__).with_name('v13_parametric_physics_iapws_cold.npz'),device=ph.z.device,domain=domain)
            if restricted.fingerprint!=ph.fingerprint:raise ValueError('Restricted physics mismatch')
            ph=restricted
    if ck.get('version')==2:
        f=c.load_family(ph,path)
        f.network_arches=[dict(f.arch) for _ in f.nets]
        return f,ck
    if ck.get('version')!=3 or ck.get('revision')!=REVISION or ck['physics_hash']!=ph.fingerprint:
        raise ValueError('Mixed neural checkpoint mismatch')
    f=c.NeuralFamily(ph,**ck['network_arches'][-1])
    for name,arch in zip(ck['network_files'],ck['network_arches']):
        file=(path.parent/name).resolve()
        if not file.is_relative_to(path.parent.resolve()):raise ValueError('Invalid network path')
        net=c.ConditionalNet(**arch).to(ph.z)
        net.load_state_dict(torch.load(file,map_location=ph.z.device,weights_only=True))
        f.nets.append(net.requires_grad_(False))
    f.dts=ck['dts'];f.elapsed=ck['elapsed'];f.network_arches=ck['network_arches']
    return f,ck


def branch_candidate(ph, source, candidate, output):
    src=Path(source);cand=Path(candidate);out=Path(output)
    report=json.loads((cand/'report.json').read_text())
    original=(src/'family.pt').read_bytes()
    if not report['passed'] or report['source_manifest_sha256']!=hashlib.sha256(original).hexdigest():
        raise ValueError('Candidate not validated against this frozen history')
    family,ck=load_family(ph,src/'family.pt')
    if abs(report['t0']-family.elapsed)>1e-10 or report['target']!=ck['config']['target']:
        raise ValueError('Candidate seam/acceptance policy mismatch')
    out.mkdir(exist_ok=False);(out/'networks').mkdir()
    for name in ck['network_files']:
        file=(src/name).resolve()
        if not file.is_relative_to(src.resolve()):raise ValueError('Invalid source path')
        shutil.copy2(file,out/name)
    arch={k:report[k] for k in ['width','depth','rank']}
    net=c.ConditionalNet(**arch).to(ph.z)
    net.load_state_dict(torch.load(cand/'candidate.pt',map_location=ph.z.device,weights_only=True))
    family.nets.append(net.requires_grad_(False));family.network_arches.append(arch)
    family.dts.append((report['t1']-report['t0'])/ph.c['K_TIME']);family.elapsed=report['t1'];family.arch=arch
    ck['version']=3;ck['revision']=REVISION;ck['network_arches']=family.network_arches
    ck['source']=str(src.resolve());ck['source_manifest_sha256']=hashlib.sha256(original).hexdigest()
    ck['records']=ck['records']+[dict(report,accepted=True,max_case_loss=max(report['validation_max'],report['fresh_max']),seconds=report['total_seconds'])]
    save_family(family,ck,out)
    shutil.copy2(cand/'report.json',out/'accepted_candidate.json')
    audit=src/'domain_audit.json'
    if not audit.exists():audit=src/'inherited_domain_audit.json'
    if audit.exists():shutil.copy2(audit,out/'inherited_domain_audit.json')
    return family,ck


def save_family(family, ck, output):
    out=Path(output);(out/'networks').mkdir(exist_ok=True)
    files=[]
    for i,net in enumerate(family.nets):
        name=f'networks/window_{i:06d}.pt';files.append(name)
        if not (out/name).exists():
            temp=(out/name).with_suffix('.tmp')
            torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},temp);temp.replace(out/name)
    ck.update(version=3,revision=REVISION,network_arches=family.network_arches,
              network_files=files,dts=family.dts,elapsed=family.elapsed)
    torch.save(ck,out/'family.tmp');(out/'family.tmp').replace(out/'family.pt')
