#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Make a copy of hipBLASLt's gfx1201 kernel tables that never selects the hang-prone kernel families.

Radeon AI PRO R9700 / RX 9070 / RX 9070 XT (gfx1201) can hang under sustained GEMM work: the kernel log shows
"MES(0) failed to respond to msg=REMOVE_QUEUE", "failed to suspend all gangs" and then a MODE1 reset. Public
reports trace it to specific hipBLASLt kernel tile families: MT128x128x32 (ROCm/TheRock#9279), MT32x32x128
(ROCm/rocm-libraries#17314) and MT16x32x256 (ROCm/rocm-libraries#18224).

What this does (the installed library is never modified):
  * OUT gets a symlink (or, with --copy, a copy) of every file in the stock library directory, except the gfx1201
    selection tables (TensileLibrary_*_gfx1201.dat or .dat.zlib) that point to a bad kernel;
  * in those tables, every selection entry that names a bad kernel is repointed to the nearest entry (log distance
    over the problem sizes M, N, batch, K) in the same table whose kernel is not bad and accepts the same problems
    (same predicates, leaving out the limits that only depend on the tile size). Newer libraries also have
    candidate lists (Prediction rows, ranked per problem by hipBLASLt): a bad candidate is dropped when a compatible
    good one stays in the list, else it is replaced by the compatible good kernel with the nearest tile size. The
    bad kernels stay in the solution list, but no table entry selects them any more.
Use it by pointing hipBLASLt at OUT:   export HIPBLASLT_TENSILE_LIBPATH=/path/to/OUT
Undo: unset HIPBLASLT_TENSILE_LIBPATH (and delete OUT). Rebuild OUT after every ROCm or PyTorch update
(--verify tells you when the stock tables have changed).

    python3 hipblaslt_patch.py --scan                    # how many table entries pick a bad kernel (changes nothing)
    python3 hipblaslt_patch.py --out ~/hipblaslt-gfx1201-patched
    python3 hipblaslt_patch.py --verify ~/hipblaslt-gfx1201-patched
Needs: Python 3.9+, numpy, msgpack.  Unofficial; not affiliated with AMD.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import time
import zlib

try:
    import msgpack
    import numpy as np
except ImportError as e:  # pragma: no cover
    sys.exit(f'{e}: install them first, e.g.  python3 -m pip install numpy msgpack')

VERSION = '1.1'
BAD = re.compile(r'_MT(128x128x32|32x32x128|16x32x256)_')
TILE_LIMITS = {'WorkgroupNumberCheck', 'BufferLoadOffsetLimitCheck', 'BufferLoadOffsetLimitCheck_Beta',
               'BufferStoreOffsetLimitCheck'}


# --- finding and reading the stock library -------------------------------------------------------------------

def lazy_file(d, arch):
    for ext in ('.dat', '.dat.zlib', '.yaml'):
        p = os.path.join(d, f'TensileLibrary_lazy_{arch}{ext}')
        if os.path.exists(p):
            return p
    return None


def resolve_stock(path, arch):
    """The directory hipBLASLt reads for this arch: the one holding TensileLibrary_lazy_<arch>.dat[.zlib]."""
    for d in (path, os.path.join(path, arch), os.path.join(path, 'library'), os.path.join(path, 'library', arch)):
        if os.path.isdir(d) and lazy_file(d, arch):
            return os.path.realpath(d)
    return None


def find_stock(arch):
    """PyTorch's hipBLASLt first (that is what PyTorch uses), then the system ROCm. PyTorch wheels either bundle it
    (torch/lib) or, from ROCm 10.0 on, use the one in AMD's rocm wheels (_rocm_sdk_libraries* in site-packages)."""
    cands = []
    try:
        import importlib.util
        spec = importlib.util.find_spec('torch')
        if spec and spec.origin:
            torch_dir = os.path.dirname(spec.origin)
            cands.append(os.path.join(torch_dir, 'lib', 'hipblaslt', 'library'))
            cands += sorted(glob.glob(os.path.join(os.path.dirname(torch_dir), '_rocm_sdk_libraries*', 'lib',
                                                   'hipblaslt', 'library')))
    except Exception:
        pass
    for root in [os.environ.get('ROCM_PATH', '')] + sorted(glob.glob('/opt/rocm*'), reverse=True):
        if root:
            cands.append(os.path.join(root, 'lib', 'hipblaslt', 'library'))
    for c in cands:
        d = resolve_stock(c, arch)
        if d:
            return d
    return None


def load(path):
    raw = open(path, 'rb').read()
    if path.endswith('.zlib'):
        raw = zlib.decompress(raw)
    return msgpack.unpackb(raw, raw=False, strict_map_key=False)


def dump(d, path):
    raw = msgpack.packb(d, use_bin_type=True)
    if path.endswith('.zlib'):
        raw = zlib.compress(raw, 9)
    with open(path + '.tmp', 'wb') as f:
        f.write(raw)
    os.replace(path + '.tmp', path)


def tables(stock, arch):
    """The gfx1201 selection tables of a stock directory (msgpack, plain or zlib-compressed)."""
    out = []
    for name in sorted(os.listdir(stock)):
        if name.startswith('TensileLibrary_') and f'_{arch}.dat' in name and not name.startswith('TensileLibrary_lazy_') \
                and (name.endswith('.dat') or name.endswith('.dat.zlib')):
            out.append(name)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# --- the patch -------------------------------------------------------------------------------------------------

def always_passes(q):
    """ClusterDimCheck (ROCm 10.0 tables; gone from 10.1 on) has the value [tile M, tile N, GSU, cluster x,
    cluster y] and checks that the work-group counts are multiples of the cluster size. With a 1 x 1 cluster, the
    only kind on gfx1201, it accepts every problem, so it says nothing about which problems a kernel takes."""
    v = q.get('value')
    return q['type'] == 'ClusterDimCheck' and isinstance(v, list) and len(v) == 5 and v[3] == 1 and v[4] == 1


def preds(sol):
    """The solution's predicates, without the limits that only depend on its tile size and checks that always pass."""
    return [q for q in sol['problemPredicate']['value'] if q['type'] not in TILE_LIMITS and not always_passes(q)]


def compat_key(sol):
    return json.dumps([sol['problemPredicate']['type'], preds(sol)], sort_keys=True)


def logkey(k):
    return np.log2(np.asarray(k, dtype=np.float64) + 1.0)


def point(key, ranged):
    """A table key as a point for the nearest-entry search. RangeMatching keys (newer libraries) are
    [M min, M max, N min, N max, batch min, batch max, K min, K max], with -1 for no limit."""
    if not ranged:
        return key
    return [(0 if j % 2 == 0 else 1 << 32) if v == -1 else v for j, v in enumerate(key)]


def tile(name):
    m = re.search(r'_MT(\d+x\d+x\d+)_', name)
    return m.group(1) if m else '?'


def tile_dims(name):
    """log2 of the macro tile (M, N, depth) in a kernel name; far away from every tile when the name has none."""
    m = re.search(r'_MT(\d+)x(\d+)x(\d+)_', name)
    return logkey([int(x) for x in m.groups()]) if m else np.full(3, 1e6)


def covers(cand, bad, multiples=False):
    """True if cand accepts every problem bad accepts (tile-size limits left out). With multiples, a kernel that
    needs the summed size K to be a multiple of 32 also covers one that needs a multiple of 128 (pass 3)."""
    a = {q['type']: q.get('value') for q in preds(cand)}
    b = {q['type']: q.get('value') for q in preds(bad)}
    if cand['problemPredicate']['type'] != bad['problemPredicate']['type'] or set(a) != set(b):
        return False
    for k, bv in b.items():
        av = a[k]
        if av == bv:
            continue
        if k in ('LeadingFree0SizesGreaterOrEqual', 'LeadingFree1SizesGreaterOrEqual') and av <= bv:
            continue
        if k == 'BiasDataTypeWhiteList' and set(av) >= set(bv):
            continue
        if multiples and k == 'BoundSizeMultiple' and isinstance(av, int) and isinstance(bv, int) and av > 0 \
                and bv % av == 0:
            continue
        return False
    return True


def bad_entries(d):
    sols = {s['index']: s['name'] for s in d.get('solutions', [])}
    found = []
    for r in d.get('library', {}).get('rows', []):
        for e in r['library']['table']:
            # newer libraries also have PredictionMatching rows, whose table is a plain list of solution indices
            i, key = (e['index'], e['key']) if isinstance(e, dict) else (e, None)
            m = BAD.search(sols[i])
            if m:
                found.append((m.group(1), key))
    return found


def is_list(r):
    """A Prediction row: its table is a plain list of candidate solution indices, not {key, index} entries."""
    return all(isinstance(e, int) for e in r['library']['table'])


def patch_list(r, sols, bad, ck, covering, used, stats):
    """A Prediction row's candidate list. hipBLASLt ranks the candidates for each problem (Origami model) and takes
    the best one whose predicates accept the problem; the list needs no order and must not be empty. A bad candidate
    is dropped when a good candidate that accepts the same problems stays in the list; otherwise it is replaced by
    the good kernel of this file with the same (else looser) predicates and the nearest tile size."""
    table = r['library']['table']
    good_here = [i for i in table if i not in bad]
    out = []; changed = False
    for i in table:
        if i not in bad:
            out.append(i)
            continue
        stats['bad_entries'] += 1
        if any(j in covering(i, True) for j in good_here):
            stats['from:' + tile(sols[i]['name'])] += 1
            stats['list_candidate_dropped'] += 1
            changed = True
            continue
        cands = [j for j in used if ck[j] == ck[i]] or sorted(covering(i, False)) or sorted(covering(i, True))
        if not cands:
            stats['no_replacement'] += 1
            out.append(i)
            continue
        want = tile_dims(sols[i]['name'])
        new = min(cands, key=lambda j: (float(((tile_dims(sols[j]['name']) - want) ** 2).sum()), j))
        stats['from:' + tile(sols[i]['name'])] += 1
        stats['to:' + tile(sols[new]['name'])] += 1
        stats['list_candidate_replaced'] += 1
        if new not in table and new not in out:
            out.append(new)
        changed = True
    r['library']['table'] = out
    return changed


def patch_table(d, stats):
    sols = {s['index']: s for s in d['solutions']}
    bad = {i for i, s in sols.items() if BAD.search(s['name'])}
    if not bad:
        return False
    ck = {i: compat_key(s) for i, s in sols.items()}
    # candidate pool: every good entry of every Matching table in this file, grouped by compat key (and key length:
    # RangeMatching keys have 8 numbers, the others 4)
    pool = collections.defaultdict(list)
    for r in d['library']['rows']:
        if is_list(r):
            continue
        ranged = r['library'].get('distance') == 'Range'
        for e in r['library']['table']:
            if e['index'] not in bad:
                pool[(ck[e['index']], len(e['key']))].append((point(e['key'], ranged), e['index']))
    pool_np = {c: (np.stack([logkey(k) for k, _ in v]), np.array([i for _, i in v])) for c, v in pool.items()}
    good_entries = [(k, i) for v in pool.values() for k, i in v]
    used = sorted({i for r in d['library']['rows'] for i in
                   (r['library']['table'] if is_list(r) else [e['index'] for e in r['library']['table']])} - bad)
    cover_cache = {}

    def covering(b, multiples):   # the good kernels that accept every problem solution b accepts
        if (b, multiples) not in cover_cache:
            cover_cache[(b, multiples)] = {i for i in used if covers(sols[i], sols[b], multiples)}
        return cover_cache[(b, multiples)]

    changed = False
    for r in d['library']['rows']:
        if is_list(r):
            changed |= patch_list(r, sols, bad, ck, covering, used, stats)
            continue
        ranged = r['library'].get('distance') == 'Range'
        keep = []
        for e in r['library']['table']:
            if e['index'] not in bad:
                keep.append(e)
                continue
            stats['bad_entries'] += 1
            c = (ck[e['index']], len(e['key']))
            here = logkey(point(e['key'], ranged))
            if c in pool_np:   # pass 1: a good kernel with exactly the same predicates
                keys, idx = pool_np[c]
                new = int(idx[int(np.argmin(((keys - here) ** 2).sum(axis=1)))])
            else:              # pass 2: a good kernel whose predicates are equal or looser
                cov = covering(e['index'], False)
                cands = [(k, i) for k, i in good_entries if len(k) == c[1] and i in cov]
                if not cands:  # pass 3: also accept a kernel whose K multiple divides the bad kernel's
                    cov = covering(e['index'], True)
                    cands = [(k, i) for k, i in good_entries if len(k) == c[1] and i in cov]
                    stats['pass3_k_multiple'] += bool(cands)
                if cands:
                    dist = ((np.stack([logkey(k) for k, _ in cands]) - here) ** 2).sum(axis=1)
                    new = cands[int(np.argmin(dist))][1]
                    stats['pass2_looser'] += 1
                elif r['predicate']['type'] == 'EqualityMatching':
                    stats['dropped_exact_size_entry'] += 1   # the TruePred table then serves that size
                    changed = True
                    continue
                else:
                    stats['no_replacement'] += 1
                    keep.append(e)
                    continue
            stats['from:' + tile(sols[e['index']]['name'])] += 1
            stats['to:' + tile(sols[new]['name'])] += 1
            e['index'] = new
            e.pop('speed', None)   # the old speed figure belonged to the bad kernel
            keep.append(e)
            changed = True
        r['library']['table'] = keep
    rows = [r for r in d['library']['rows'] if r['library']['table']]
    stats['dropped_empty_rows'] += len(d['library']['rows']) - len(rows)
    d['library']['rows'] = rows
    return changed


# --- commands --------------------------------------------------------------------------------------------------

def wait_alu_count(path):
    """gfx12 s_wait_alu instructions in a code object, counted as Unsloth does: 4-byte words whose bytes 2-3 are
    0x88 0xbf (the SOPP encoding of s_wait_alu)."""
    with open(path, 'rb') as f:
        code = f.read()
    return sum(code[i + 2:i + 4] == b'\x88\xbf' for i in range(0, len(code) - 3, 4))


def build_date_lines(stock):
    """Whether the library's gfx1200 / gfx1201 extop code includes the waits of rocm-libraries#16097."""
    root = os.path.dirname(stock) if re.fullmatch(r'gfx[0-9a-f]+', os.path.basename(stock)) else stock
    lines = []
    for arch in ('gfx1200', 'gfx1201'):
        for p in (os.path.join(root, arch, f'extop_{arch}.co'), os.path.join(root, f'extop_{arch}.co')):
            if os.path.isfile(p):
                n = wait_alu_count(p)
                lines.append(f'  extop_{arch}.co: {n:,} s_wait_alu instructions, so this build '
                             f'{"includes" if n else "does not include"} rocm-libraries#16097 '
                             '(gfx12 SGPR read-hazard waits, merged 2026-11-24)')
                break
    if not lines:
        return ['  no extop_gfx1200.co or extop_gfx1201.co found, so the rocm-libraries#16097 check was skipped']
    return lines + ['  (information only: this dates the build; it is NOT a sign that the hangs or wrong results are fixed)']


def scan(stock, arch):
    per_family = collections.Counter(); hit_tables = 0
    names = tables(stock, arch)
    for name in names:
        found = bad_entries(load(os.path.join(stock, name)))
        if found:
            hit_tables += 1
            per_family.update(f for f, _ in found)
    print(f'{stock}\n  {len(names)} {arch} selection tables; {hit_tables} of them select a hang-prone kernel')
    for fam in ('128x128x32', '32x32x128', '16x32x256'):
        print(f'  MT{fam}: {per_family[fam]:,} table entries')
    print('\n'.join(build_date_lines(stock)))
    return 0


def build(stock, arch, out, copy):
    os.makedirs(out, exist_ok=True)
    stats = collections.Counter(); t0 = time.time(); patched = {}; unchanged = {}
    todo = set(tables(stock, arch))
    for name in sorted(os.listdir(stock)):
        src = os.path.join(stock, name); dst = os.path.join(out, name)
        if os.path.lexists(dst):
            if os.path.isdir(dst) and not os.path.islink(dst):
                shutil.rmtree(dst)
            else:
                os.remove(dst)
        if name in todo:
            d = load(src)
            if d.get('library', {}).get('type') == 'Problem' and patch_table(d, stats):
                dump(d, dst)
                patched[name] = sha256(src)
                continue
            unchanged[name] = bad_entries(d)   # bad entries of a table with no replacement for any of them
        if copy:
            (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)
        else:
            os.symlink(src, dst)
    left = []   # check: no entry in a written table still selects a bad kernel (plus those of unchanged tables)
    for name in sorted(set(patched) | {n for n, found in unchanged.items() if found}):
        found = bad_entries(load(os.path.join(out, name))) if name in patched else unchanged[name]
        left += [{'table': name, 'family': f, 'key': k} for f, k in found]
    manifest = {'tool': f'hipblaslt_patch.py {VERSION}', 'made': time.strftime('%F %T'), 'stock': stock,
                'arch': arch, 'bad_families': BAD.pattern, 'copy': copy, 'patched_tables': len(patched),
                'bad_entries_left': len(left), 'left': left, 'stats': dict(stats), 'stock_sha256': patched}
    json.dump(manifest, open(os.path.join(out, 'hipblaslt_patch-manifest.json'), 'w'), indent=1)
    s = dict(stats)
    n = s.get('bad_entries', 0)
    print(f'stock {stock}\nout   {out}\n{len(patched)} tables patched: {n - len(left):,} of {n:,} entries moved away '
          f'from the hang-prone families in {time.time() - t0:.0f} s')
    for k in sorted(s):
        if k.startswith('from:'):
            print(f'  {k[5:]}: {s[k]:,}')
    if left:
        print(f'{len(left)} entr{"y" if len(left) == 1 else "ies"} had no compatible replacement and still select a '
              'hang-prone kernel (listed in hipblaslt_patch-manifest.json):')
        for x in left[:10]:
            where = 'candidate list' if x['key'] is None else f'sizes {x["key"]}'
            print(f'  {x["table"]}  {where}  MT{x["family"]}')
    print(f'\nNow:  export HIPBLASLT_TENSILE_LIBPATH={out}')
    return 0


def verify(out):
    mpath = os.path.join(out, 'hipblaslt_patch-manifest.json')
    if not os.path.exists(mpath):
        print(f'{out} was not made by hipblaslt_patch.py (no manifest)'); return 2
    m = json.load(open(mpath))
    problems = []
    for name, h in m['stock_sha256'].items():
        src = os.path.join(m['stock'], name)
        if not os.path.exists(src) or sha256(src) != h:
            problems.append(f'stock table changed or gone: {name}')
    broken = [n for n in os.listdir(out) if os.path.islink(os.path.join(out, n))
              and not os.path.exists(os.path.join(out, n))]
    problems += [f'broken link: {n}' for n in broken[:5]]
    if os.path.isdir(m['stock']) and set(tables(m['stock'], m['arch'])) - set(os.listdir(out)):
        problems.append('the stock library has new tables')
    if problems:
        print('REBUILD NEEDED (ROCm or PyTorch was updated?):'); print('\n'.join('  ' + p for p in problems[:10]))
        return 1
    print(f'OK: {out} matches the stock library it was made from ({m["patched_tables"]} patched tables, '
          f'{m["bad_entries_left"]} left on a hang-prone kernel)')
    return 0


def main():
    ap = argparse.ArgumentParser(description="Patch hipBLASLt's gfx1201 tables to avoid the hang-prone kernels.")
    ap.add_argument('--stock', help='hipBLASLt library directory (default: PyTorch\'s bundled one, else /opt/rocm)')
    ap.add_argument('--arch', default='gfx1201')
    ap.add_argument('--out', help='where to write the patched copy')
    ap.add_argument('--copy', action='store_true', help='copy the unchanged files instead of symlinking them')
    ap.add_argument('--scan', action='store_true', help='only count the table entries that pick a bad kernel')
    ap.add_argument('--verify', metavar='OUT', help='check that OUT still matches its stock library')
    a = ap.parse_args()
    if a.verify:
        sys.exit(verify(a.verify))
    stock = resolve_stock(a.stock, a.arch) if a.stock else find_stock(a.arch)
    if not stock:
        sys.exit(f'no hipBLASLt library for {a.arch} found{" in " + a.stock if a.stock else ""}: pass --stock DIR '
                 f'(the directory with TensileLibrary_lazy_{a.arch}.dat or .dat.zlib)')
    if a.scan:
        sys.exit(scan(stock, a.arch))
    if not a.out:
        sys.exit('--out DIR is needed (or --scan to only look)')
    out = os.path.abspath(os.path.expanduser(a.out))
    if os.path.realpath(out) == stock:
        sys.exit('--out must not be the stock directory')
    sys.exit(build(stock, a.arch, out, a.copy))


if __name__ == '__main__':
    main()
