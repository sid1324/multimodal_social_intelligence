"""Sanity check of an edited checkpoint against the base: which tensors differ, by how much, and nothing else.

For every safetensors shard: if the file is byte-identical to the base shard (APFS clone) it is reported as such;
otherwise every tensor is compared. For each differing tensor: dtype, Frobenius norm of (edited - base), norm of
the base tensor, relative change, and the numerical rank of the difference (singular values above 0.1% of the
largest) for up to --rank-max tensors.
Also checks that the set of differing tensors equals the list recorded in EDIT.json.
usage: verify_ckpt.py NAME [--rank-max 4]
Output: prints a table and writes checkpoints/<NAME>/VERIFY.json
"""
import argparse
import filecmp
import json

import mlx.core as mx
import numpy as np

import we_common as wc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--rank-max', type=int, default=4)
    ap.add_argument('--cpu', action='store_true', help='run the comparison on the CPU (keeps the GPU free for another job)')
    args = ap.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    dest = wc.CKPT / args.name
    meta = json.loads((dest / 'EDIT.json').read_text())
    expected = {t['tensor'] for t in meta['edited_tensors']}
    shards = sorted(p.name for p in wc.BASE.glob('*.safetensors'))
    assert shards == sorted(p.name for p in dest.glob('*.safetensors')), 'shard list differs'
    rows, identical_files, n_same, n_total = [], [], 0, 0
    for shard in shards:
        if filecmp.cmp(wc.BASE / shard, dest / shard, shallow=False):
            identical_files.append(shard)
            continue
        a, b = mx.load(str(wc.BASE / shard)), mx.load(str(dest / shard))
        assert set(a) == set(b), f'tensor names differ in {shard}'
        for k in sorted(a):
            n_total += 1
            if a[k].dtype == b[k].dtype and bool(mx.array_equal(a[k], b[k]).item()):
                n_same += 1
                continue
            base64 = np.array(a[k].astype(mx.float32)).astype(np.float64)  # norms in float64 (float32 sums of 5e7 terms drift)
            d = np.array(b[k].astype(mx.float32)).astype(np.float64) - base64
            row = {'tensor': k, 'shard': shard, 'shape': list(d.shape), 'dtype_base': str(a[k].dtype).split('.')[-1],
                   'dtype_edited': str(b[k].dtype).split('.')[-1], 'diff_fro': float(np.linalg.norm(d)),
                   'base_fro': float(np.linalg.norm(base64)), 'diff_absmax': float(np.abs(d).max())}
            row['rel'] = row['diff_fro'] / row['base_fro']
            if len([r for r in rows if 'rank' in r]) < args.rank_max:
                s = np.linalg.svd(d, compute_uv=False)
                # singular values above 0.1% of the largest: float32 rounding of (W + delta) leaves noise near 1e-7,
                # which a stricter threshold would count as rank for the tiny task-arithmetic deltas
                row['rank'] = int((s > 1e-3 * s[0]).sum())
                row['top_singular_values'] = [float(x) for x in s[:3]]
                # share of the squared Frobenius norm in the leading singular directions. Rank-2 edits stored in bf16
                # are "rank 2 plus rounding noise", so their numerical rank is high while top-2 energy stays near 1.
                tot = float((s ** 2).sum())
                row['energy_top2'], row['energy_top16'], row['energy_top18'] = (float((s[:r] ** 2).sum() / tot) for r in (2, 16, 18))
            rows.append(row)
        del a, b
        mx.clear_cache()
    differing = {r['tensor'] for r in rows}
    out = {'name': args.name, 'identical_shard_files': identical_files, 'tensors_compared_in_rewritten_shards': n_total,
           'tensors_bit_identical_in_rewritten_shards': n_same, 'n_differing': len(rows), 'matches_EDIT_json': differing == expected,
           'unexpected': sorted(differing - expected), 'missing': sorted(expected - differing), 'differing': rows}
    (dest / 'VERIFY.json').write_text(json.dumps(out, indent=1))
    print(f"{args.name}: {len(rows)} tensors differ from base; {n_same}/{n_total} tensors in rewritten shards are bit-identical; "
          f"byte-identical shard files: {identical_files}; matches EDIT.json: {out['matches_EDIT_json']}")
    for r in rows[:8]:
        print(f"  {r['tensor']:62} {r['dtype_base']}->{r['dtype_edited']} |diff|_F {r['diff_fro']:.4g} |W|_F {r['base_fro']:.4g} rel {r['rel']:.3g}"
              + (f" rank(>0.1%) {r['rank']} energy top2 {r['energy_top2']:.4f} top16 {r['energy_top16']:.4f}" if 'rank' in r else ''))
    if len(rows) > 8:
        fro = np.array([r['diff_fro'] for r in rows]); rel = np.array([r['rel'] for r in rows])
        print(f"  ... {len(rows)} tensors: |diff|_F min {fro.min():.4g} median {np.median(fro):.4g} max {fro.max():.4g}; rel median {np.median(rel):.3g}")
    print('VERIFY_DONE', args.name)


if __name__ == '__main__':
    main()
