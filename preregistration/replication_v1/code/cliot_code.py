# -*- coding: utf-8 -*-
"""Code-level subject: cliot::epds_score (CRAN cliot 1.0.0, GPL-3), executed unmodified with Rscript.

Usage: python cliot_code.py <cliot_R_file> <outdir>
Writes <outdir>/cliot_mutants.json: for the original and every mutant, the outputs (total, interpretation,
action, flag) on all 112 combinations of (sum of items 1-9, item 10), the only quantities the decision lines read.
"""
import json, os, re, subprocess, sys, tempfile, itertools


def extract(path):
    src = open(path, encoding='utf-8').read()
    i = src.index('epds_score <- function(')
    depth = 0; j = src.index('{', i)
    for k in range(j, len(src)):
        if src[k] == '{': depth += 1
        elif src[k] == '}':
            depth -= 1
            if depth == 0:
                return src[i:k + 1]
    raise ValueError('function end not found')


# (line pattern to mutate, list of (description, old, new)) - applied to the first occurrence of `old` in that line
REL = ['<', '<=', '>', '>=', '==', '!=']


def mutants(fn):
    lines = fn.split('\n'); out = []

    def add(desc, li, old, new, family):
        l2 = lines[li].replace(old, new, 1)
        if l2 != lines[li]:
            m = lines.copy(); m[li] = l2; out.append(dict(desc=desc, family=family, line=li, code='\n'.join(m)))

    for li, l in enumerate(lines):
        s = l.strip()
        if s.startswith('if (total_score < 10)'):
            for r in REL:
                if r != '<': add('L%d total<10: < -> %s' % (li, r), li, 'total_score < 10', 'total_score %s 10' % r, 'threshold')
            for c in (9, 11): add('L%d total<10: 10 -> %d' % (li, c), li, 'total_score < 10', 'total_score < %d' % c, 'threshold')
        if 'total_score >= 10 && total_score <= 12' in s:
            for r in REL:
                if r != '>=': add('L%d >=10: >= -> %s' % (li, r), li, 'total_score >= 10', 'total_score %s 10' % r, 'threshold')
                if r != '<=': add('L%d <=12: <= -> %s' % (li, r), li, 'total_score <= 12', 'total_score %s 12' % r, 'threshold')
            for c in (9, 11): add('L%d >=10: 10 -> %d' % (li, c), li, 'total_score >= 10', 'total_score >= %d' % c, 'threshold')
            for c in (11, 13): add('L%d <=12: 12 -> %d' % (li, c), li, 'total_score <= 12', 'total_score <= %d' % c, 'threshold')
            add('L%d && -> ||' % li, li, '&&', '||', 'threshold')
        if s.startswith('if (q10_self_harm > 0)'):
            for r in REL:
                if r != '>': add('L%d q10>0: > -> %s' % (li, r), li, 'q10_self_harm > 0', 'q10_self_harm %s 0' % r, 'flag')
            for c in (-1, 1): add('L%d q10>0: 0 -> %d' % (li, c), li, 'q10_self_harm > 0', 'q10_self_harm > %d' % c, 'flag')
        if s == 'suicide_risk <- TRUE':
            add('L%d TRUE -> FALSE' % li, li, 'TRUE', 'FALSE', 'flag')
        if s.startswith('action <- paste('):
            m = lines.copy(); m[li] = '    action <- action'
            out.append(dict(desc='L%d action prefix removed' % li, family='flag', line=li, code='\n'.join(m)))
        if s == 'total_score <- sum(inputs)':
            add('L%d total without item 10' % li, li, 'sum(inputs)', 'sum(inputs[1:9])', 'mapping')
        for lit in re.findall(r'"([^"]+)"', l):
            if s.startswith(('interpretation <-', 'action <-')) and 'paste' not in s:
                add('L%d string "%s" -> ""' % (li, lit[:30]), li, '"%s"' % lit, '""', 'string')
    return out


def combos():
    for s9, q10 in itertools.product(range(28), range(4)):
        v = []; r = s9
        for _ in range(9):
            x = min(3, r); v.append(x); r -= x
        yield s9, q10, v + [q10]


def run_r(code_list):
    """Run each function variant on all 112 representative vectors; returns list of output lists."""
    vecs = [v for _, _, v in combos()]
    with tempfile.TemporaryDirectory() as d:
        fns = []
        for k, c in enumerate(code_list):
            fns.append(c.replace('epds_score <- function(', 'f%d <- function(' % k, 1))
        script = '\n\n'.join(fns) + '\n' + 'V <- matrix(c(%s), ncol=10, byrow=TRUE)\n' % ','.join(str(x) for v in vecs for x in v)
        script += 'out <- c()\nfor (k in 0:%d) { f <- get(paste0("f", k)); for (i in 1:nrow(V)) { a <- as.list(V[i,]);\n' % (len(code_list) - 1)
        script += '  r <- tryCatch(do.call(f, a), error=function(e) list(EPDS_Total_Score=NA, Interpretation="ERROR", Action_Plan=conditionMessage(e), Suicide_Risk_Flag=NA));\n'
        script += '  out <- c(out, paste(k, i, r$EPDS_Total_Score, r$Interpretation, r$Action_Plan, r$Suicide_Risk_Flag, sep="\\t")) } }\n'
        script += 'writeLines(out, "%s/out.tsv")\n' % d
        open(os.path.join(d, 's.R'), 'w').write(script)
        subprocess.run(['Rscript', os.path.join(d, 's.R')], check=True, capture_output=True)
        res = [[None] * len(vecs) for _ in code_list]
        for line in open(os.path.join(d, 'out.tsv'), encoding='utf-8'):
            k, i, *rest = line.rstrip('\n').split('\t')
            res[int(k)][int(i) - 1] = rest
    return res


def main():
    fn = extract(sys.argv[1]); outdir = sys.argv[2]; os.makedirs(outdir, exist_ok=True)
    ms = mutants(fn)
    res = run_r([fn] + [m['code'] for m in ms])
    orig = res[0]
    keys = [(s9, q10) for s9, q10, _ in combos()]
    for m, r in zip(ms, res[1:]):
        diff = [k for k, a, b in zip(keys, orig, r) if a != b]
        m['equivalent'] = len(diff) == 0
        m['killing_combos'] = diff
        m.pop('code')
    json.dump(dict(original_function=fn, combos=keys, original_outputs=orig, mutants=ms), open(os.path.join(outdir, 'cliot_mutants.json'), 'w'), indent=1)
    print('mutants', len(ms), 'equivalent', sum(m['equivalent'] for m in ms))
    for m in ms:
        print(m['family'], m['equivalent'], m['desc'])


if __name__ == '__main__':
    main()
