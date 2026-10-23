import json, re
t=open('../main_template.tex').read(); B=json.load(open('blocks.json'))
def rep(a,b):
    global t
    assert a in t, a[:70]; t=t.replace(a,b)
rep("A geometry-residualised estimator came close but rejected at roughly twice the nominal node-level rate when SC strength depended on position and FC contained structure independent of SC.",
    "A geometry-residualised estimator came close but exceeded the nominal band (node-level type-I \\BENCH{cellall:S1:gsfc_spline|parametric}) when SC strength depended on position and FC contained structure independent of SC.")
rep("removing either ingredient restored its node-level rate.","in a targeted check, removing either ingredient brought its node-level rate back into the band.")
rep("Calibration fit: exploration-subject means against generator means at $g=0$ (8 draws per generator).","Calibration fit: exploration-subject means against generator means at $g=0$.")
rep("Fitted values and the match of 14 summary statistics are given","Fitted values and the match of summary statistics are given")
rep("binary map-level rates with 100--200 replicates have Monte-Carlo SE of roughly 0.015--0.02 (Supplementary Table~\\ref{tab:s-history}).","binary map-level rates estimated from \\BENCH{reps:permfwer}--\\BENCH{reps:mainnull} replicates carry Monte-Carlo error that is not small relative to the width of the calibration band (Supplementary Table~\\ref{tab:s-history}).")
rep("The partial correlation given linear distance also rejected above the band (\\BENCH{node:range:partial_corr_distance|parametric:mica} and \\BENCH{node:range:partial_corr_distance|parametric:domhof}).",
    "The partial correlation given linear distance exceeded the band in \\BENCH{partial:nabove:mica} (MICA-like) and \\BENCH{partial:nabove:domhof} (HCP-like) of the \\BENCH{cert:nnull:amended} null cells (range \\BENCH{node:range:partial_corr_distance|parametric:mica} and \\BENCH{node:range:partial_corr_distance|parametric:domhof}).")
rep("The strength-preserving weight null was anti-conservative for every estimator in S1/S2 (\\BENCH{s12:wperm_str:range}), and binary rewiring was erratic (\\BENCH{s12:rewire:range}).",
    "Under the strength-preserving weight null, node-level type-I in S1 was \\BENCH{s1:wperm_str:cheap3:range} for raw SFC, partial $r\\,|\\,D$ and gSFC (range over S1/S2 and all estimators \\BENCH{s12:wperm_str:range}), and binary rewiring was erratic (\\BENCH{s12:rewire:range}).")
rep("In the benchmark this null was anti-conservative (\\BENCH{s12:wperm_str:range} node-level in S1/S2).","In the benchmark this null was liberal in S1 (node-level type-I \\BENCH{s1:wperm_str:cheap3:range} for raw SFC, partial $r\\,|\\,D$ and gSFC).")
rep("Within the generators tested, the failure therefore requires","In this check, the failure required")
rep("At fixed $g$, the node-mean estimates of gSFC and partial $r\\,|\\,D$ decreased with SC density, the estimates of raw SFC and VR $R^2$ were positive at $g=0$ at every density and node count,",
    "At $g=$ \\BENCH{g:moderate}, the node-mean estimates of gSFC and partial $r\\,|\\,D$ decreased with SC density; at $g=0$, the node-mean estimates of raw SFC and VR $R^2$ were positive at every density, node count and hub spread;")
rep("In the full-generator null cells (S2, $g=0$), raw regional SFC had a node-mean value of",
    "In the full-generator null cells (S2, $g=0$), raw regional SFC was positive at every parcel (node mean over replicates; minimum \\BENCH{synth:rawmin:S2:mica} MICA-like and \\BENCH{synth:rawmin:S2:domhof} HCP-like; Figure~\\ref{fig:F1}) and had a cell-mean value of")
rep("for gSFC (Figure~\\ref{fig:F1}). With","for gSFC. With")
rep("In our benchmark, raw regional SFC was positive at every parcel when FC did not depend on SC at all,","In our benchmark, the node-mean of raw regional SFC was positive at every parcel when FC did not depend on SC at all,")
rep("(\\BENCH{reps:mainnull} replicates per $g=0$ cell, 100 per $g=$ \\BENCH{g:moderate} cell)","(\\BENCH{reps:g00} replicates per $g=0$ cell, \\BENCH{reps:g05} per $g=$ \\BENCH{g:moderate} cell)")
rep("Each group pools G1 and G2, 50 replicates each,","Each group pools G1 and G2, \\BENCH{synth:reps:mica} replicates each,")
rep("(S2, $g=0$; G1 and G2, 50 replicates each, MICA-like calibration)","(S2, $g=0$; G1 and G2, \\BENCH{synth:reps:mica} replicates each, MICA-like calibration)")
rep("Pairs that reject at $g=0$ (raw SFC with parametric or edge-shuffle inference, VR $R^2$) are omitted from (c, d).","Panels c and d show the pairs named in the legend; markers at $g=0$ and $g=$ \\BENCH{g:moderate} show binary rewiring and the strength-preserving weight null.")
sp=B['spatial'].replace("which is why the SC weight null is part of the primary test.","which is why C1, C2 and D1 use the SC weight null.")
assert sp!=B['spatial']
sc=B['scen_table'].replace(", plus calibrated-density cells reproducing each dataset's empirical density","")
assert sc!=B['scen_table']
for k,v in [('intro',B['intro']),('data_to_estimators',B['data_to_estimators']),('est_raw_to_partial',B['est_raw_to_partial']),('gsfc',B['gsfc']),('incr_to_nulls_end',B['incr_to_nulls_end']),('spatial',sp),('scen_table',sc)]:
    rep(f'%%BLOCK:{k}%%',v)
open('scfc_repo/manuscript/main.tex','w').write(t)
print(sorted(set(re.findall(r'PARAM\{[^}]*\}',t))))
for w in ['primary estimator','H2','H3','certified estimator','primary test']:
    print(w, t.count(w))
