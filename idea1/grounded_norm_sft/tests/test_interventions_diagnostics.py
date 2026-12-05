"""Detached CPU evidence only; no pretrained model assets."""
import pytest
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as native
from grounded_norm_sft.interventions.endpoints import delta_endpoint
from grounded_norm_sft.interventions.diagnostics import endpoint_record


def test_delta_detached_matches_native_and_preserves_gradients():
    torch.manual_seed(42)
    q,k,v = [torch.randn(1,4,1,2,requires_grad=True) for _ in range(3)]
    g = -torch.rand(1,4,1)
    beta = torch.rand(1,4,1)
    z = torch.randn_like(v,requires_grad=True)
    source = torch.tensor([[True,False,False,False]])
    rows = torch.tensor([[False,False,True,True]])
    norm = native.Qwen3_5RMSNormGated(2,eps=3e-6)
    proj = torch.nn.Linear(2,3)
    records=[]
    def callback(**values):
        assert all(not t.requires_grad for t in values.values() if isinstance(t,torch.Tensor))
        records.append(endpoint_record(site=0,family='D',ordinal=2,source=source,rows=rows,**values))
    kwargs=dict(source=source,rows=rows,norm=norm,out_proj=proj,kernel=native.torch_chunk_gated_delta_rule)
    a=delta_endpoint(q,k,v,g,beta,z,**kwargs)
    ga=torch.autograd.grad(a.sum(),(q,k,v,z,*norm.parameters(),*proj.parameters()),retain_graph=True)
    b=delta_endpoint(q,k,v,g,beta,z,diagnostic=callback,**kwargs)
    gb=torch.autograd.grad(b.sum(),(q,k,v,z,*norm.parameters(),*proj.parameters()))
    assert torch.equal(a,b)
    assert all(torch.equal(x,y) for x,y in zip(ga,gb))
    y=native.torch_chunk_gated_delta_rule(q,k,v,g=g,beta=beta,use_qk_l2norm_in_kernel=True)[0]
    e=native.torch_chunk_gated_delta_rule(q,k,v.masked_fill(source[...,None,None],0),g=g,beta=beta,use_qk_l2norm_in_kernel=True)[0]
    expected=e[rows].float().norm(dim=-1)/y[rows].float().norm(dim=-1).clamp_min(1e-8)
    torch.testing.assert_close(torch.tensor(records[0]['readout_norm_ratio']),expected)
    assert records[0]['native_epsilon']==3e-6
    normalized=norm.weight*(y.float()*torch.rsqrt(y.float().square().mean(-1,keepdim=True)+3e-6)).to(y.dtype)
    torch.testing.assert_close(torch.tensor(records[0]['normalized_rms']['clean']), normalized[rows].square().mean(-1).sqrt())
    gated=norm(y.reshape(-1,2),z.reshape(-1,2)).reshape_as(y)
    torch.testing.assert_close(torch.tensor(records[0]['postgate_rms']['clean']),gated[rows].float().square().mean(-1).sqrt())
    torch.testing.assert_close(torch.tensor(records[0]['projected_norm']['mixture']),b[rows].float().norm(dim=-1))


def test_zero_flags_finite_fail_closed():
    rows=torch.tensor([[False,True]])
    source=~rows
    y=torch.ones(1,2,1,2)
    zero=torch.zeros_like(y)
    out=y.flatten(2)
    kwargs=dict(site=0,family='D',ordinal=0,source=source,rows=rows,clean_readout=y,
                excluded_readout=zero,clean_normalized=y,excluded_normalized=zero,
                clean_postgate=y,excluded_postgate=zero,clean_output=out,
                excluded_output=torch.zeros_like(out),output=out*.75,native_epsilon=1e-6)
    result=endpoint_record(**kwargs)
    assert result['joint_low_signal']==[[True]]
    assert result['excluded_rms']==[[0.0]]
    kwargs['output']=out*float('nan')
    with pytest.raises(FloatingPointError):
        endpoint_record(**kwargs)


@pytest.mark.parametrize('family',['D','FA'])
def test_checkpoint_records_once_and_preserves_output_gradient(family):
    from test_interventions_adapters import fixture_model, masks, site
    from grounded_norm_sft.interventions.native_adapters import native_site
    import copy
    model=fixture_model()
    reference=copy.deepcopy(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    source,rows=masks()
    ids=torch.tensor([[1,2,3,4,5,6]])
    records=[]
    with native_site(site(model,family),arm='H-T',source=source,rows=rows,diagnostic=records.append,ordinal=4):
        output=model(ids).logits
        output.square().sum().backward()
    with native_site(site(reference,family),arm='H-T',source=source,rows=rows):
        expected=reference(ids).logits
        expected.square().sum().backward()
    assert len(records)==1
    assert records[0]['family']==family and records[0]['ordinal']==4
    assert torch.equal(output,expected)
    for a,b in zip(model.parameters(),reference.parameters()):
        if a.grad is not None:
            assert torch.equal(a.grad,b.grad)
