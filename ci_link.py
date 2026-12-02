import math
import streamlit as st
import plotly.graph_objects as go
from scipy.stats import norm, chi2

from core.ci_link import bounds, variance_bounds

PAGE = "Test à l’aide de l’intervalle de confiance"

def show(key,a,center,se,dist,layout,param='mu',total=None,df=None, known=None, approximate=False, numerator=None):
    st.subheader('Test d’hypothèses à l’aide d’un intervalle de confiance')
    alt=st.radio('Nature du test',['bilateral','gauche','droite'],format_func=lambda x:{'bilateral':'Bilatéral','gauche':'Unilatéral à gauche','droite':'Unilatéral à droite'}[x],key=key+'alt',horizontal=True)
    sym={'mu':r'\mu','p':'p','var':r'\sigma^2','sd':r'\sigma','b0':r'\beta_0','b1':r'\beta_1'}[param]; name={'mu':'Moyenne','p':'Proportion','var':'Variance','sd':'Écart-type','b0':'Constante','b1':'Pente'}[param]
    if param=='p': v=st.number_input('Proportion hypothétique',0.000001,.999999,.25,key=key+'v')
    elif param in ('var','sd'): v=st.number_input(name+' hypothétique',min_value=.000001,value=max(.000001,float(center)),key=key+'v')
    else: v=st.number_input(name+' hypothétique',value=float(center),key=key+'v')
    l,h=variance_bounds(total,df,a,alt) if param in ('var','sd') else bounds(center,se,dist,a,alt)
    if param=='sd': l,h=(math.sqrt(x) if math.isfinite(x) else x for x in (l,h))
    from core.formatting import fmt as f, percent, plain
    reject=v<l or v>h
    h0,h1={'bilateral':('=',r'\neq'),'gauche':(r'\geq','<'),'droite':(r'\leq','>')}[alt]
    st.markdown('**i) Les hypothèses du test**')
    st.latex(rf'\begin{{cases}}H_0:{sym}{h0}{f(v)}\\H_1:{sym}{h1}{f(v)}\end{{cases}}')
    st.markdown('**ii) Construction et calcul de l’intervalle de confiance**')
    level=f(100*(1-a),6)
    ic=rf'IC_{{{level}\%}}({sym})'
    left = "[" if math.isfinite(l) else "]"
    right = "]" if math.isfinite(h) else "["
    kind='bilatéral' if alt=='bilateral' else 'unilatéral'
    source='correspondant à la nature du test'
    st.write(f'Puisque α = {plain(a)}, on utilise l’intervalle de confiance {kind} à {percent(1-a)} {source} :')
    tail=a/2 if alt=='bilateral' else a
    st.latex(rf'\alpha={f(a)},\quad '+(rf'\alpha/2={f(tail)}' if alt=='bilateral' else rf'1-\alpha={f(1-a)}'))
    from ci_explain import construction
    variance=param in ('var','sd')
    approximate=approximate or param=='p'
    if variance:
        d=chi2(df); qh=d.isf(tail); ql=d.ppf(tail)
        prob=r'\alpha/2' if alt=='bilateral' else r'\alpha'
        qlo=rf'\chi^2_{{\nu;{prob}}}'; qhi=rf'\chi^2_{{\nu;1-{prob}}}'
        A=numerator or 'A'
        with st.expander('Démonstration : construction de l’intervalle',expanded=False):
            construction(alt,sym,'','',(qlo,qhi),'Q',variance=True,numerator=A,sd=param=='sd')
        low=rf'\frac{{{f(total)}}}{{{f(qh)}}}' if alt!='gauche' else r'-\infty'
        high=rf'\frac{{{f(total)}}}{{{f(ql)}}}' if alt!='droite' else r'+\infty'
        symbolic_low=rf'\frac{{{A}}}{{{qhi}}}' if alt!='gauche' else r'-\infty'
        symbolic_high=rf'\frac{{{A}}}{{{qlo}}}' if alt!='droite' else r'+\infty'
        if param=='sd':
            if alt!='gauche': low=rf'\sqrt{{{low}}}'; symbolic_low=rf'\sqrt{{{symbolic_low}}}'
            if alt!='droite': high=rf'\sqrt{{{high}}}'; symbolic_high=rf'\sqrt{{{symbolic_high}}}'
        st.latex(rf'\nu={df},\quad A_{{obs}}={f(total)}')
        if alt!='gauche': st.latex(rf'\chi^2_{{{df};{f(1-tail)}}}\approx {f(qh)}')
        if alt!='droite': st.latex(rf'\chi^2_{{{df};{f(tail)}}}\approx {f(ql)}')
        st.caption('Seules les valeurs strictement positives du paramètre sont admissibles.')
    else:
        student=getattr(getattr(dist,'dist',None),'name',None)=='t'
        nu=int(dist.args[0]) if student else None
        prob=r'1-\alpha/2' if alt=='bilateral' else r'1-\alpha'
        qs=rf't_{{{prob};{nu}}}' if student else rf'z_{{{prob}}}'
        qnum=rf't_{{{f(1-tail)};{nu}}}' if student else rf'z_{{{f(1-tail)}}}'
        est,err,estobs,errobs={
            'mu':(r'\bar X',r'\sigma/\sqrt n' if known else r'S/\sqrt n',r'\bar x',r'\sigma/\sqrt n' if known else r's/\sqrt n'),
            'p':(r'\hat P',r'\sqrt{\hat P(1-\hat P)/n}',r'\hat p',r'\sqrt{\hat p(1-\hat p)/n}'),
            'b0':('B_0','S_{B_0}','b_0','s_{b_0}'), 'b1':('B_1','S_{B_1}','b_1','s_{b_1}') }[param]
        with st.expander('Démonstration : construction de l’intervalle',expanded=False):
            construction(alt,sym,est,err,qs,'T' if student or (param=='mu' and not known) else 'Z',approximate)
        q=dist.isf(tail)
        st.latex(rf'{qnum}\approx {f(q)}')
        symbolic_low=rf'{est}-{qs}({err})' if alt!='gauche' else r'-\infty'
        symbolic_high=rf'{est}+{qs}({err})' if alt!='droite' else r'+\infty'
        low=rf'{f(center)}-{f(q)}\times {f(se,6)}' if alt!='gauche' else r'-\infty'
        high=rf'{f(center)}+{f(q)}\times {f(se,6)}' if alt!='droite' else r'+\infty'
    st.latex(rf'{ic}={left}{symbolic_low}\ ;\ {symbolic_high}{right}')
    st.write('Après observation :')
    if not variance:
        st.latex(rf'{ic}={left}{symbolic_low.replace(err,errobs).replace(est,estobs)}\ ;\ {symbolic_high.replace(err,errobs).replace(est,estobs)}{right}')
    st.write('En substituant les valeurs numériques :')
    st.latex(rf'{ic}\approx {left}{low}\ ;\ {high}{right}')
    st.latex(rf'{ic}\approx {left}{f(l)}\ ;\ {f(h)}{right}')
    st.markdown('**iii) Règle de décision**')
    null=sym+'_0' if param in ('mu','p', 'sd') else (r'\sigma_0^2' if param=='var' else rf'\beta_{{{param[-1]},0}}')
    from decision import comparison
    if alt=='droite':
        st.latex(rf'\text{{Rejet de }}H_0\iff {null}<L')
        st.latex(rf'\text{{Non-rejet de }}H_0\iff {null}\geq L')
        comp=rf'{null}={f(v,8)} {comparison(v,l)} {f(l,8)}\approx L'
    elif alt=='gauche':
        st.latex(rf'\text{{Rejet de }}H_0\iff {null}>U')
        st.latex(rf'\text{{Non-rejet de }}H_0\iff {null}\leq U')
        comp=rf'{null}={f(v,8)} {comparison(v,h)} {f(h,8)}\approx U'
    else:
        st.latex(rf'\text{{Rejet de }}H_0\iff {null}<L\quad\text{{ou}}\quad {null}>U')
        st.latex(rf'\text{{Non-rejet de }}H_0\iff L\leq {null}\leq U')
        comp=rf'{f(l,8)} {comparison(l,v)} {f(v,8)} {comparison(v,h)} {f(h,8)}'
    st.markdown('**Conclusion :**')
    st.latex(comp)
    st.latex(rf'{f(v)}'+(r'\notin ' if reject else r'\in ')+ic)
    st.write(('On rejette donc' if reject else 'On ne rejette donc pas')+f' H₀ au seuil de {percent(a)}.')
    relation={'bilateral':'différente de','gauche':'inférieure à','droite':'supérieure à'}[alt]
    st.write(('Les données permettent de conclure que ' if reject else 'Les données ne permettent pas de conclure que ')+f'la {name.lower()} est statistiquement (ou significativement) {relation} {plain(v)}.')
    if param=='p': st.warning('Test de Wald : erreur-type estimée avec p̂. Il peut différer du test de score utilisant p₀. Les bornes brutes sont affichées.');
    if param=='p' and (l<0 or h>1): st.caption('Le paramètre p reste compris entre 0 et 1 ; les bornes infinies indiquent une absence de borne de confiance de ce côté.')
    finite=[v,center]+[x for x in (l,h) if math.isfinite(x)]; pad=max(max(finite)-min(finite),abs(center)*.01, .0001)*.2
    left=min(finite)-pad; right=max(finite)+pad
    fig=go.Figure(go.Scatter(x=[max(l,left),min(h,right)],y=[0,0],mode='lines+markers',name='IC',line=dict(width=5))); fig.add_trace(go.Scatter(x=[v],y=[0],mode='markers',name='Valeur hypothétique',marker=dict(size=13,color='#be185d'))); 
    if not math.isfinite(l): fig.add_annotation(x=left,y=0,text='← −∞',showarrow=False,yshift=18)
    if not math.isfinite(h): fig.add_annotation(x=right,y=0,text='+∞ →',showarrow=False,yshift=18)
    fig.add_vrect(x0=left,x1=max(l,left),fillcolor='#dc2626',opacity=.10,line_width=0,layer='below') if math.isfinite(l) else None
    fig.add_vrect(x0=min(h,right),x1=right,fillcolor='#dc2626',opacity=.10,line_width=0,layer='below') if math.isfinite(h) else None
    st.caption('Les zones rouges représentent les valeurs hypothétiques conduisant au rejet ; le segment représente l’intervalle de confiance.')
    fig.update_yaxes(visible=False,range=[-1,1]); fig.update_xaxes(range=[left,right]); st.plotly_chart(layout(fig,name,height=220),use_container_width=True)
