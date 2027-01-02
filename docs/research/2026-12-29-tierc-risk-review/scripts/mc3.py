exec(open('mc2.py').read().split("opts={")[0])
G=['T4','L4','A10','L40S','A100-40GB']
for name,ks in [('A 12/12/12/6/6',[12,12,12,6,6]),('12/16/16/6/6',[12,16,16,6,6]),('12/16/16/5/5',[12,16,16,5,5]),('12/14/14/5/5',[12,14,14,5,5])]:
    K=dict(zip(G,ks)); row=[]
    for sd in (0.0,0.01,0.02):
        p,per,pf,gk,c=sim(K,sigma_day=sd,struct={('L40S',0.8):-0.03,('A100-40GB',0.8):-0.03})
        row.append(f'drift{sd:.0%}: all {p:.2f} (L4 {gk["L4"]:.2f} A10 {gk["A10"]:.2f} L40S {gk["L40S"]:.2f})')
    print(f'{name:16s} ${c:5.1f} | '+' | '.join(row))
