"""End-to-end R3 contract checks, without requiring the Ubuntu toolchains."""
import hashlib
import json
import sys
import tarfile
from collections import Counter
from types import SimpleNamespace

import pytest

from data import build_agent_r3_polish as agent
from data import build_go_r3_polish as go
from data import build_py_r3_polish as py
from data import build_testgen_r3_polish as tg
from data import r3_common as common
from eval.run_go_multifile_eval import build_go_mf_messages
from verifier.agent_sandbox import parse_tool_calls, locked
from verifier.go_multifile_sandbox import FILE_BLOCK_RE
from verifier.testgen_sandbox import verify_testgen_candidate


from pathlib import Path

_DIST = Path(__file__).resolve().parents[1] / "dist"
_R3_A_BUNDLES = (
    "knurl_py_v3_r2_bundle.tar.gz",
    "knurl_testgen_v1_bundle.tar.gz",
    "knurl_agent_v3_r2_bundle.tar.gz",
    "knurl_go_r2_bundle.tar.gz",
)


@pytest.mark.skipif(
    not all((_DIST / name).is_file() for name in _R3_A_BUNDLES),
    reason="requires local R2 training bundles in dist/",
)
@pytest.mark.parametrize('kind,builder,count,source,fresh', [
    ('python',py,1100,'synthesis',663), ('testgen',tg,1000,'new',960),
    ('agent',agent,1000,'recovery',800), ('go',go,1100,'multifile',440),
])
def test_end_to_end(tmp_path, monkeypatch, kind,builder,count,source,fresh):
    # Native verification has its own strict CLI. Exercise portable mode on CI.
    monkeypatch.setattr(common.shutil,'which',lambda _: None)
    splits=builder.build()
    assert list(map(len,splits))==[count,128]
    assert Counter(r['source'] for r in splits[0])[source]==fresh
    path=tmp_path/'bundle.tar.gz'
    common.publish(path,kind,splits,False)
    assert tuple(splits)==common.load_bundle(path)
    with tarfile.open(path) as archive:
        manifest=json.load(archive.extractfile('manifest.json'))
        for name in ('train','val'):
            data=archive.extractfile(name+'.jsonl').read()
            assert manifest['splits'][name]['sha256']==hashlib.sha256(data).hexdigest()
    for rows in splits:
        for row in rows:
            msgs=row['messages']
            assert msgs[-1]['role']=='assistant'
            if kind=='agent':
                calls=[parse_tool_calls(m)[0] for m in msgs[2:-1:2]]
                assert calls[-1]==('finish',{}) and len(calls)<=8
                for name,args in calls:
                    if name in ('edit_file','write_file'):
                        assert not locked(common.Path(args['path']))
                if row['source']=='recovery':
                    assert [n for n,_ in calls if n!='read_file']==['edit_file','run_tests']*2+['finish']
                    runs=[m['content'] for m in msgs if m.get('name')=='run_tests']
                    assert 'AssertionError' in runs[0] and 'OK' in runs[1]


@pytest.mark.parametrize('spec',go.PACKAGES,ids=lambda spec:spec[0])
def test_go_prompt_and_patch(spec):
    for variant in range(18):
        fixed,broken,tests=go.package(spec,variant)
        msgs=go.multifile(spec,variant,False)['messages']
        diag=msgs[1]['content'].split('output\n```\n')[1].split('\n```')[0]
        task=SimpleNamespace(broken_files=broken,compiler_error=diag)
        assert msgs[:2]==build_go_mf_messages(task)
        patch={p:s.strip()+'\n' for p,s in FILE_BLOCK_RE.findall(msgs[2]['content'])}
        assert patch and broken|patch==fixed
        assert all(fixed[p]!=broken[p] for p in patch)
        assert 'func TestContract(' in tests


def test_real_sandbox_and_survivor():
    t,_=tg.task('python','frame_tail','weighted',4)
    result=verify_testgen_candidate(t,t.reference_tests,reject_load_errors=True)
    assert result.tests_pass and result.mutants_killed==2
    t.mutants[1].code=t.reference_code
    with pytest.raises(ValueError,match='survivor'):
        tg.check_python(t)


@pytest.mark.parametrize('flag',['--strict-compilers','--verify-compilers'])
def test_missing_compilers(monkeypatch,flag):
    monkeypatch.setattr(sys,'argv',['build',flag])
    monkeypatch.setattr(common.shutil,'which',lambda _:None)
    with pytest.raises(SystemExit) as exc:
        common.main('go',go.build,['go'])
    assert exc.value.code==2


def test_collision_and_size_gates(monkeypatch):
    monkeypatch.setattr(common,'exclusions',lambda:{common.digest('blocked')})
    row=dict(task_id='ok',messages=[dict(role='user',content='example')])
    with pytest.raises(ValueError,match='duplicate'):
        common.validate([[],[row,dict(row,task_id='other')]])
    with pytest.raises(ValueError,match='collision'):
        common.validate([[dict(row,task_id='blocked')],[]])
    row['messages'][0]['content']='x'*12289
    with pytest.raises(ValueError,match='oversized'):
        common.validate([[row],[]])


def test_go_strict_checks_both_states(monkeypatch):
    calls=[]
    monkeypatch.setattr(go,'verify',lambda files,tests,broken=False:calls.append(broken))
    go.multifile(go.PACKAGES[0],0,True)
    assert calls==[True,False]
