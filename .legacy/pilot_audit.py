from pathlib import Path
import numpy as np
import pandas as pd
import torch
from controllers import mpc
from controllers.base import shared_case
from controllers.episodes import split_episodes
from tools import compare_grid as grid

ROOT = Path('results/pilots/pilot_20261220_230958')
OUT = ROOT / 'analysis'


def replay(name):
    config = mpc.Config()
    case = shared_case(config.case_path)
    bess = case.bess[0].config
    windows = split_episodes(case)[1]
    raw, states, trace = [], [], []
    original = grid.policy
    def policy(*args):
        if name in grid.LEARNED:
            path = ROOT/name/'actor.pt'
            act = grid.LEARNED[name].policy(path)
            specialist = getattr(act,'specialist',None)
            if specialist is None:
                specialist = next(cell.cell_contents.specialist for cell in act.__closure__ if hasattr(cell.cell_contents,'specialist'))
            specialist.actor.network.register_forward_hook(lambda _, x, y: (states.append(x[0]),raw.append(y))[-1])
        else:
            act = original(*args)
        def run(m):
            command = act(m)
            run.base = getattr(act,'base',command[...,0].sum(1))
            trace.append(np.column_stack((m['index'],m['soc'],command[...,0].sum(1),abs(command[...,1]).sum(1),case.prices[m['index'],0])))
            return command
        return run
    grid.policy = policy
    try:
        rows = pd.DataFrame(grid.evaluate(name,case,config,bess,windows))
    finally:
        grid.policy = original
    rows.to_csv(OUT/f'{name}_windows.csv',index=False)
    df = pd.DataFrame(np.vstack(trace),columns=['index','soc','p_kw','abs_q','buy'])
    if raw:
        z = torch.cat(raw)
        if 'sac' in name:
            z = z.chunk(2,dim=1)[0]
        u = z.tanh()
        for j in range(u.shape[1]):
            df[f'z{j}'],df[f'u{j}'] = z[:,j].numpy(),u[:,j].numpy()
        if 'td3' in name:
            specialist = grid.LEARNED[name].trainer(torch.load(ROOT/name/'actor.pt',map_location='cpu',weights_only=False)['settings'])
            specialist.prepare()
            specialist.critic.load_state_dict(torch.load(ROOT/name/'actor.pt',map_location='cpu',weights_only=False)['critic'])
            x = torch.cat(states)
            a = specialist.actor.project(x,u).requires_grad_()
            q = specialist.critic.q1(x,a)
            grad = torch.autograd.grad(q.sum(),a)[0]
            for j in range(u.shape[1]):
                df[f'grad{j}'] = grad[:,j].numpy()
    df.to_csv(OUT/f'{name}_steps.csv',index=False)
    print(name,rows.cost.sum(),rows.voltage_excess_pu_h.sum(),rows.vuf_excess_pct_h.sum(),rows.net_error_max_kw.max(),flush=True)


def main(names):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    for name in names:
        replay(name)


def plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    import json
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#ccd4de','text.color':'#122e47','xtick.color':'#54677a','ytick.color':'#54677a',
        'axes.titleweight':'bold','axes.titlecolor':'#122e47','font.size':10})
    agents = ['sac','td3','ppo']
    colors = ['#006f85','#c24629','#5542b2']
    pdf = PdfPages(OUT/'pilot.pdf')
    def page(title,subtitle,rows=2,cols=3):
        fig,axes = plt.subplots(rows,cols,figsize=(15,8.5))
        fig.subplots_adjust(left=.075,right=.97,bottom=.10,top=.81,hspace=.61,wspace=.31)
        fig.text(.045,.918,title,fontsize=22,weight='bold')
        fig.text(.045,.866,subtitle,fontsize=12)
        for ax in axes.flat:
            ax.grid(axis='y',color='#dfe6ec')
            ax.set_axisbelow(True)
            ax.tick_params(length=0,pad=6)
        fig.text(.045,.022,'BESS   /   5bus_v3      •      Piloto 41      •      Validação de 2023      •      12 janelas de 7 dias',color='#54677a')
        return fig,axes
    def save(fig,name):
        fig.savefig(OUT/(name+'.png'),dpi=145)
        pdf.savefig(fig)
        plt.close(fig)
    def curve(name):
        return pd.read_csv(ROOT/name/'curve.csv')
    def train(name):
        return pd.read_json(ROOT/name/'training.jsonl',lines=True)
    def line(ax,x,y,i,label):
        ax.plot(x,y,color=colors[i],marker='o',ms=3,lw=1.7)
        ax.set_title(label,loc='left',pad=10)
        ax.set_xlim(left=0)
        ax.ticklabel_format(axis='y',useOffset=False)
    fig,axes=page('Aprendizado dos seis controladores','Estrela = política selecionada   •   Tracejados nos diretos = ociosa (cinza) e MPC (verde)   •   Custos dos residuais em escalas próprias')
    for j,prefix in enumerate(['','residual_']):
        for i,name in enumerate(agents):
            df=curve(prefix+name)
            best=df.loc[df.score.idxmax()]
            ax=axes[j,i]
            line(ax,df.steps/1000,df.cost_chf,i,name.upper()+('  /  CMDP' if j else '  /  direto'))
            ax.scatter(best.steps/1000,best.cost_chf,s=170,marker='*',edgecolor='#122e47',color='#ffcb54',zorder=4)
            if not j:
                for base,c in [('idle','#677383'),('mpc','#17966a')]:
                    ax.axhline(pd.read_csv(OUT/f'{base}_windows.csv').cost.sum(),color=c,ls='--',lw=1)
            if not i: ax.set_ylabel('Especialista (CHF)' if j else 'Custo T4 ajustado (CHF)')
            if j: ax.set_xlabel('Transições (mil)')
    save(fig,'learning')
    fig,axes=page('Restrição de tensão e multiplicador','Acima de zero há violação do orçamento. O multiplicador é medido durante o treino e a violação na validação.')
    for i,name in enumerate(agents):
        df=curve('residual_'+name)
        line(axes[0,i],df.steps/1000,df.gap*8064,i,name.upper()+'  /  desvio (pu·h)')
        axes[0,i].axhline(0,color='#17966a',ls='--')
        t=train('residual_'+name)
        line(axes[1,i],t.total_steps/1000,t.voltage_multiplier,i,'Multiplicador (CHF/pu·h)')
        axes[1,i].set_xlabel('Transições (mil)')
    save(fig,'voltage')
    fig,axes=page('SAC direto   /   de onde vem a piora?','A estrela no primeiro painel de aprendizado identifica o melhor custo. Aqui comparamos esse ponto à última validação.',2,2)
    s=[json.loads(l) for l in (ROOT/'sac/validation.jsonl').read_text().splitlines()]
    d=curve('sac')
    v=[pd.DataFrame(s[k-1]['monthly']) for k in d.episode]
    a,b=v[d.score.idxmax()],v[-1]
    delta=b-a
    delta['month']=a.month
    delta.to_csv(OUT/'sac_delta.csv',index=False)
    line(axes[0,0],d.steps/1000,[m.raw_cost.sum() for m in v],0,'Conta e desgaste antes da liquidação (CHF)')
    line(axes[0,1],d.steps/1000,[100*m.soc_final.mean() for m in v],0,'SoC médio no fim das semanas (%)')
    for ax in axes[0]:ax.set_xlabel('Transições (mil)')
    ax=axes[1,0]
    ax.bar(a.month,delta.raw_cost,color='#cb5833',label='Conta e desgaste')
    ax.bar(a.month,delta.terminal_energy_cost,color='#006f85',label='Liquidação')
    ax.set_xticks(range(1,13))
    ax.set_title('Diferença por mês de validação (CHF)',loc='left')
    ax.legend(frameon=False,fontsize=9)
    ax=axes[1,1]
    ax.plot(a.month,a.soc_final*100,'o-',color='#006f85',label='Melhor')
    ax.plot(b.month,b.soc_final*100,'o-',color='#cb5833',label='Última')
    ax.set_xticks(range(1,13))
    ax.set_title('SoC final por mês de validação (%)',loc='left')
    ax.legend(frameon=False)
    save(fig,'sac')

    def steps(name):
        return pd.read_csv(OUT/f'{name}_steps.csv')
    direct,res=steps('td3'),steps('residual_td3')
    fig,axes=page('TD3   /   saturação nos melhores atores','8.064 decisões por controlador   •   Saturação definida por |tanh(z)| > 0,999   •   P positivo carrega a bateria',2,2)
    ax=axes[0,0]
    for name,i in [('td3',1),('sac',0),('mpc',2)]:
        soc=steps(name).soc.values.reshape(-1,12).mean(1)
        ax.plot(np.arange(672)/4,soc*100,color=colors[i],label=name.upper())
    ax.set_title('SoC médio das 12 semanas (%)',loc='left')
    ax.set_xlabel('Horas desde o início da janela')
    ax.legend(ncol=3,loc='center right')
    labels=['Direto','P₁','P₂','Q A','Q B','Q C']
    u=np.column_stack([direct.u0,res.filter(regex='^u')])
    ax=axes[0,1]
    ax.bar(labels,100*(abs(u)>.999).mean(0),color='#f4b597',label='Saturada')
    ax.bar(labels,100*(abs(u)==1).mean(0),color='#ae4126',label='Exatamente ±1')
    ax.legend(loc='lower left')
    ax.set_title('Frequência por saída (%)',loc='left')
    ax=axes[1,0]
    z=np.column_stack([direct.z0,res.filter(regex='^z')])
    ax.boxplot(z,showfliers=False,patch_artist=True,boxprops={'facecolor':'#f4b597'},medianprops={'color':'#122e47'})
    ax.set_xticks(range(1,7),labels)
    ax.axhspan(-3.8,3.8,color='#d1efe8')
    ax.set_title('Entrada da tanh • verde indica |z| < 3,8',loc='left')
    ax=axes[1,1]
    for n,i in [('idle',0),('mpc',2),('residual_td3',1)]:
        vals=pd.read_csv(OUT/f'{n}_windows.csv')
        ax.plot(vals.month,vals.vuf_excess_pct_h,'o-',color=colors[i],label={'idle':'Ociosa','mpc':'MPC','residual_td3':'TD3 residual'}[n])
    ax.set_xticks(range(1,13))
    ax.set_title('Excesso de VUF por mês de validação (%·h)',loc='left')
    ax.legend(ncol=3,fontsize=8)
    save(fig,'td3')
    pdf.close()


if __name__ == '__main__':
    main(['td3','sac','ppo','idle','residual_td3','mpc'])
    plots()
