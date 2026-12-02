import numpy as np
import streamlit as st
import plotly.graph_objects as go
from scipy.stats import t,f,chi2
from core.regression import fit,raw_fit,inference
from core.formatting import fmt,plain,percent

PAGES=['Modèle et estimateurs MCO','Propriétés des MCO','Décomposition de la variance et R²','Hypothèses et propriétés statistiques','Tests individuels de Student','Test de significativité globale de Fisher','Intervalles de confiance','Test à l’aide de l’intervalle de confiance']
X='1400 1600 1700 1875 1100 1550 2350 2450 1425 1700'; Y='245 312 279 308 199 219 405 324 319 255'

def equations(*lines): st.latex(r'\begin{aligned}'+r'\\[5pt]'.join(lines)+r'\end{aligned}')
def proof_mco():
    st.latex(r'Y_i=\beta_0+\beta_1X_i+\varepsilon_i'); st.latex(r'\hat y_i=b_0+b_1x_i,\qquad e_i=y_i-\hat y_i')
    st.markdown('**Problème de minimisation**'); st.latex(r'\min_{b_0,b_1}SCR=\min_{b_0,b_1}\sum_{i=1}^n(y_i-b_0-b_1x_i)^2')
    st.markdown('**Conditions du premier ordre (CPO)**')
    equations(r'\frac{\partial SCR}{\partial b_0}&=-2\sum_i(y_i-b_0-b_1x_i)=0',r'\frac{\partial SCR}{\partial b_1}&=-2\sum_ix_i(y_i-b_0-b_1x_i)=0')
    st.latex(r'\begin{cases}nb_0+b_1\sum_i x_i=\sum_i y_i\\ b_0\sum_i x_i+b_1\sum_i x_i^2=\sum_i x_iy_i\end{cases}')
    equations(r'nb_0+b_1n\bar x&=n\bar y',r'b_0&=\bar y-b_1\bar x')
    equations(r'(\bar y-b_1\bar x)n\bar x+b_1\sum_i x_i^2&=\sum_i x_iy_i',r'b_1(\sum_i x_i^2-n\bar x^2)&=\sum_i x_iy_i-n\bar x\bar y',r'b_1&=\frac{\sum_i x_iy_i-n\bar x\bar y}{\sum_i x_i^2-n\bar x^2}',r'&=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2}=\frac{\operatorname{cov}(x,y)}{s_x^2}')
    st.latex(r'\boxed{b_0=\bar y-b_1\bar x}\qquad b_1=r\frac{s_y}{s_x}\quad(s_y>0)')
    st.markdown('**Condition d’existence et d’unicité** : les valeurs de x ne doivent pas toutes être identiques. La Hessienne est définie positive si et seulement si :')
    st.latex(r's_x^2>0\iff S_{xx}=\sum_i(x_i-\bar x)^2>0'); st.latex(r'H=2\begin{pmatrix}n&\sum_i x_i\\\sum_i x_i&\sum_i x_i^2\end{pmatrix},\quad\det H=4nS_{xx}>0')
    st.write('Si Sxx = 0, la pente et la constante ne sont pas identifiées séparément.')

def properties():
    st.latex(r'\hat y(\bar x)=b_0+b_1\bar x=\bar y')
    st.markdown('**Somme des résidus : première CPO**')
    equations(r'\sum_i e_i&=\sum_i(y_i-\hat y_i)',r'&=\sum_i(y_i-b_0-b_1x_i)',r'&=\sum_i[y_i-(\bar y-b_1\bar x)-b_1x_i]',r'&=\sum_i(y_i-\bar y)-b_1\sum_i(x_i-\bar x)',r'&=(n\bar y-n\bar y)-b_1(n\bar x-n\bar x)=0')
    st.markdown('**Somme des produits : deuxième CPO**')
    equations(r'\sum_i x_ie_i&=\sum_i x_i(y_i-\hat y_i)',r'&=\sum_i x_iy_i-b_0\sum_i x_i-b_1\sum_i x_i^2',r'&=\sum_i x_iy_i-(\bar y-b_1\bar x)n\bar x-b_1\sum_i x_i^2',r'&=S_{xy}-b_1S_{xx}',r'&=S_{xy}-\frac{S_{xy}}{S_{xx}}S_{xx}=0')
    st.latex(r'\sum_i\hat y_i e_i=b_0\sum_i e_i+b_1\sum_i x_ie_i=0')

def decomposition():
    equations(r'y_i-\bar y&=(\hat y_i-\bar y)+e_i',r'\sum_i(y_i-\bar y)^2&=\sum_i(\hat y_i-\bar y)^2+\sum_i e_i^2+2\sum_i e_i(\hat y_i-\bar y)')
    equations(r'\sum_i e_i(\hat y_i-\bar y)&=\sum_i e_i(b_0+b_1x_i-\bar y)',r'&=(b_0-\bar y)\sum_i e_i+b_1\sum_i x_ie_i=0')
    st.latex(r'\boxed{SCT=SCE+SCR}\qquad SST=SSE+SSR')
    equations(r'SCE&=\sum_i(\hat y_i-\bar y)^2',r'&=\sum_i(b_0+b_1x_i-\bar y)^2',r'&=\sum_i(\bar y-b_1\bar x+b_1x_i-\bar y)^2',r'&=b_1^2\sum_i(x_i-\bar x)^2')
    st.latex(r'R^2=\frac{SCE}{SCT}=1-\frac{SCR}{SCT}=r^2\quad(SCT>0)')

def assumptions():
    st.markdown('1. Relation linéaire dans la population.\n2. Les valeurs de X sont fixes ou X est indépendant du terme d’erreur.\n3. Moyenne nulle et homoscédasticité.\n4. Absence d’autocorrélation.')
    st.latex(r'E(\varepsilon_i)=0,\quad E(\varepsilon_i^2)=\sigma^2,\quad E(\varepsilon_i\varepsilon_j)=0\ (i\ne j)')
    st.write('Pour les lois exactes de Student, Fisher et khi-deux, on ajoute la normalité conjointe des erreurs conditionnellement aux X (avec covariance σ²I). Les résultats classiques sont conditionnels aux X ; en cas de X aléatoires, les hypothèses doivent valoir conditionnellement au vecteur des X.')
    st.latex(r'E(B_j\mid X)=\beta_j,\quad j=0,1')
    st.latex(r'\operatorname{var}(B_1\mid X)=\frac{\sigma^2}{S_{xx}},\quad\operatorname{var}(B_0\mid X)=\sigma^2(\frac1n+\frac{\bar x^2}{S_{xx}})')
    st.latex(r's_e^2=\frac{SCR}{n-2},\quad s_{b_1}^2=\frac{s_e^2}{S_{xx}},\quad s_{b_0}^2=s_e^2(\frac1n+\frac{\bar x^2}{S_{xx}})')
    st.latex(r'\widehat{\operatorname{cov}}(b_0,b_1)=-\bar x s_{b_1}^2')

def regression_page(page,layout,distribution):
    st.title(page); st.caption('Cours 9 · Régression simple avec constante · b₀ et b₁ : valeurs observées des estimateurs B₀ et B₁')
    with st.sidebar:
        mode=st.radio('Données de régression',['Observations individuelles','Statistiques résumées','Sommes brutes (TP9, exercice 5)'],key='reg_mode')
        try:
            if mode.startswith('Observations'):
                example=st.selectbox('Exemple',['TP9 — Exercice 2','TP9 — Exercice 3','TP10 — Exercice 1','Cours 9','Données personnalisées'])
                examples={'TP9 — Exercice 2':('1 2 3 4 5','3 7 5 11 14'),'TP9 — Exercice 3':('1 3 4 6 8 10 12 14 14 18','8 5 8 7 6 3 5 2 4 2'),'TP10 — Exercice 1':('83 83 82 79 77 74 74 73 67 63','1250 1300 1200 950 800 1200 1200 1000 700 600'),'Cours 9':(X,Y),'Données personnalisées':('1 2 3 4 5','3 7 5 11 14')}
                dx,dy=examples[example]; x=np.array([float(v.replace(',','.')) for v in st.text_area('Valeurs de x',dx,key='reg_x_'+example).split()]); y=np.array([float(v.replace(',','.')) for v in st.text_area('Valeurs de y',dy,key='reg_y_'+example).split()]); r=raw_fit(x,y)
            elif mode.startswith('Sommes'):
                x=y=None; n=st.number_input('n',2,1000000,16,key='reg_raw_n'); sx=st.number_input('Somme des x',value=855.); sy=st.number_input('Somme des y',value=3660.); sx2=st.number_input('Somme des x²',value=53721.); sy2=st.number_input('Somme des y²',value=974458.); sxy=st.number_input('Somme des xy',value=228647.); r=fit(n,sx/n,sy/n,sx2-sx*sx/n,sy2-sy*sy/n,sxy-sx*sy/n)
            else:
                x=y=None; n=st.number_input('n',2,1000000,20,key='reg_n'); xb=st.number_input('Moyenne de x',value=18.,key='reg_xb'); yb=st.number_input('Moyenne de y',value=42.,key='reg_yb'); xx=st.number_input('Sxx (somme centrée)',value=180.,key='reg_xx'); yy=st.number_input('Syy (somme centrée)',value=450.,key='reg_yy'); xy=st.number_input('Sxy (somme des produits centrés)',value=-225.,key='reg_xy'); r=fit(n,xb,yb,xx,yy,xy)
        except ValueError as e: st.error(str(e)); st.stop()
        alpha=st.slider('Seuil α (%)',0.1,50.,5.,0.1,key='reg_alpha')/100
    n=r['n']; df=n-2; b0,b1=r['b0'],r['b1']; xx,yy,xy=r['sxx'],r['syy'],r['sxy']; sce,scr=r['sce'],r['scr']; se2=r['se2']
    for c,k in zip(st.columns(5),['n','b0','b1','r2','se2']): c.metric({'n':'n','b0':'b₀','b1':'b₁','r2':'R²','se2':'sₑ²'}[k],plain(r[k]) if r[k] is not None else 'Non défini')
    st.latex(rf'\bar x={fmt(r["xbar"])},\quad\bar y={fmt(r["ybar"])},\quad S_{{xx}}={fmt(xx)},\quad S_{{yy}}={fmt(yy)},\quad S_{{xy}}={fmt(xy)}')
    if mode.startswith('Sommes'):
        equations(rf'S_{{xx}}&=\sum_i x_i^2-n\bar x^2={fmt(sx2)}-{n}({fmt(sx/n)})^2\approx {fmt(xx)}',rf'S_{{yy}}&=\sum_i y_i^2-n\bar y^2={fmt(sy2)}-{n}({fmt(sy/n)})^2\approx {fmt(yy)}',rf'S_{{xy}}&=\sum_i x_iy_i-n\bar x\bar y={fmt(sxy)}-{n}({fmt(sx/n)})({fmt(sy/n)})\approx {fmt(xy)}')
    if page==PAGES[0]:
        with st.expander('Démonstration complète des MCO',expanded=True): proof_mco()
        equations(rf'b_1&=\frac{{S_{{xy}}}}{{S_{{xx}}}}=\frac{{{fmt(xy)}}}{{{fmt(xx)}}}\approx {fmt(b1)}',rf'b_0&=\bar y-b_1\bar x\approx {fmt(r["ybar"])}-({fmt(b1)})({fmt(r["xbar"])})\approx {fmt(b0)}')
        if x is not None:
            a0=x-r['xbar']; c0=y-r['ybar']; st.subheader('Tableau de calcul'); st.dataframe({'i':np.arange(1,n+1),'xᵢ':x,'yᵢ':y,'xᵢ − x̄':a0,'yᵢ − ȳ':c0,'(xᵢ − x̄)²':a0*a0,'(yᵢ − ȳ)²':c0*c0,'Produit centré':a0*c0},hide_index=True)
            grid=np.linspace(x.min(),x.max(),100); fig=go.Figure(go.Scatter(x=x,y=y,mode='markers',name='Observations')); fig.add_trace(go.Scatter(x=grid,y=b0+b1*grid,name='Droite MCO'))
            a=st.slider('Déplacement de la constante',-100.,100.,0.,key='reg_shift'); k=st.slider('Multiplicateur de la pente',-2.,3.,1.,key='reg_mult'); pred=b0+a+k*b1*x
            fig.add_trace(go.Scatter(x=grid,y=b0+a+k*b1*grid,name='Droite explorée',line=dict(dash='dash'))); st.plotly_chart(layout(fig,'x','y'),use_container_width=True); st.metric('SCR de la droite explorée',plain(np.sum((y-pred)**2))); st.metric('SCR minimale',plain(scr))
            st.dataframe({'x':x,'y':y,'ŷ':b0+b1*x,'e':y-b0-b1*x},hide_index=True)
        else: st.info('Les observations individuelles sont nécessaires pour afficher le nuage de points.')
        xp=st.number_input('Valeur de x pour une prévision',value=float(r['xbar']),key='reg_predict'); st.latex(rf'\hat y={fmt(b0)}+({fmt(b1)})({fmt(xp)})\approx {fmt(b0+b1*xp)}')
    elif page==PAGES[1]:
        properties()
        if x is not None:
            e=y-b0-b1*x; st.dataframe({'x':x,'y':y,'ŷ':b0+b1*x,'e':e,'xe':x*e},hide_index=True); st.write(f'Somme des résidus : {sum(e):.3g} ; somme des produits : {sum(x*e):.3g} (erreurs numériques possibles).')
        else: st.latex(rf'S_{{xy}}-b_1S_{{xx}}={fmt(xy)}-({fmt(b1)})({fmt(xx)})\approx0')
    elif page==PAGES[2]:
        decomposition(); equations(rf'SCE&=b_1^2 S_{{xx}}\approx({fmt(b1)})^2({fmt(xx)})\approx {fmt(sce)}',rf'SCR&=SCT-SCE\approx {fmt(yy)}-{fmt(sce)}={fmt(scr)}')
        if x is not None:
            yh=b0+b1*x; st.dataframe({'yᵢ':y,'ŷᵢ':yh,'(yᵢ − ȳ)²':(y-r['ybar'])**2,'(ŷᵢ − ȳ)²':(yh-r['ybar'])**2,'eᵢ²':(y-yh)**2},hide_index=True)
        if yy>0:
            st.latex(rf'R^2=\frac{{{fmt(sce)}}}{{{fmt(yy)}}}\approx {fmt(r["r2"])}'); fig=go.Figure(go.Bar(x=[sce],y=['SCT'],orientation='h',name='SCE')); fig.add_trace(go.Bar(x=[scr],y=['SCT'],orientation='h',name='SCR')); fig.update_layout(barmode='stack'); st.plotly_chart(layout(fig,'Sommes des carrés',height=250),use_container_width=True)
        else: st.warning('SCT = 0 : R² et la corrélation ne sont pas définis.')
    elif page==PAGES[3]:
        assumptions()
        if df>0: equations(rf's_e^2&=\frac{{{fmt(scr)}}}{{{n}-2}}\approx {fmt(se2)}',rf's_{{b_1}}&=\sqrt{{\frac{{{fmt(se2)}}}{{{fmt(xx)}}}}}\approx {fmt(r["se1"])}',rf's_{{b_0}}&=\sqrt{{{fmt(se2)}(\frac1{{{n}}}+\frac{{({fmt(r["xbar"])})^2}}{{{fmt(xx)}}})}}\approx {fmt(r["se0"])}')
    else:
        st.info('Inférence exacte sous les hypothèses classiques et de normalité conjointe du cours 9.')
        if df<=0 or not se2: st.warning('Inférence non définie : il faut n > 2 et une variance résiduelle strictement positive.'); return
        if page==PAGES[7]:
            from ci_link import show
            param=st.radio('Paramètre',['b1','b0','var','sd'],format_func=lambda v:{'b1':'Pente β₁','b0':'Constante β₀','var':'Variance des erreurs','sd':'Écart-type des erreurs'}[v],horizontal=True,key='reg_ci_test_param')
            if param in ('b0','b1'): show('reg_ci_test_'+param,alpha,r[param],r['se'+param[-1]],t(df),layout,param=param)
            else: show('reg_ci_test_'+param,alpha,se2 if param=='var' else se2**.5,0,chi2(df),layout,param=param,total=scr,df=df,numerator="SCR")
        elif page==PAGES[4]:
            from types import SimpleNamespace
            from decision import comparison
            j=st.radio('Coefficient',[1,0],format_func=lambda j:'Pente β₁' if j else 'Constante β₀',horizontal=True); null=st.number_input('Valeur sous H₀',value=0.); alt=st.radio('Nature du test',['bilateral','gauche','droite'],horizontal=True); z,p,q=inference(r,j,null,alt,alpha); b,se=r[f'b{j}'],r[f'se{j}']; h0,h1={'bilateral':('=',r'\ne'),'gauche':(r'\ge','<'),'droite':(r'\le','>')}[alt]
            st.markdown('**i) Les hypothèses du test**'); st.latex(rf'\begin{{cases}}H_0:\beta_{j}{h0}{fmt(null)}\\H_1:\beta_{j}{h1}{fmt(null)}\end{{cases}}'); st.markdown('**ii) Statistique de test**'); equations(rf'T&=\frac{{B_{j}-\beta_{{{j},0}}}}{{S_{{B_{j}}}}}\sim t_{{n-2}}=t_{{{df}}}\quad\text{{(à la frontière de }}H_0\text{{)}}',rf'T_{{obs}}&=\frac{{b_{j}-\beta_{{{j},0}}}}{{s_{{b_{j}}}}}\approx\frac{{{fmt(b)}-({fmt(null)})}}{{{fmt(se,6)}}}\approx {fmt(z)}')
            rr=SimpleNamespace(statistic=z,pvalue=p,alpha=alpha,alternative=alt,critical=(-q,q) if alt=='bilateral' else (q,),df=df,normal_reference=False,reject=p<alpha)
            view=st.radio('Surface',['critical','p','both'],format_func=lambda v:{'critical':'Régions critiques','p':'p-value','both':'Superposition'}[v],horizontal=True); st.plotly_chart(distribution(rr,view),use_container_width=True)
            # Local decision wording: regression uses n−2, not the mean module's n−1.
            st.markdown('**iii) Règle de décision**'); st.latex(rf't_{{{fmt(1-alpha/2 if alt=="bilateral" else alpha if alt=="gauche" else 1-alpha)};{df}}}\approx {fmt(q)}'); st.latex(r'|T_{obs}|>q' if alt=='bilateral' else r'T_{obs}<q' if alt=='gauche' else r'T_{obs}>q'); st.latex(rf'\text{{p-value}}={"2P(T>|T_{obs}|)" if alt=="bilateral" else "P(T<T_{obs})" if alt=="gauche" else "P(T>T_{obs})"}\approx {fmt(p,6)}'); st.markdown('**Conclusion :**'); st.latex(rf'{fmt(abs(z) if alt=="bilateral" else z)} {comparison(abs(z) if alt=="bilateral" else z,q)} {fmt(q)}'); st.write(('On rejette' if p<alpha else 'On ne rejette pas')+f' H₀ au seuil de {percent(alpha)}.'); st.write(('Les données permettent' if p<alpha else 'Les données ne permettent pas')+' de conclure que '+('la pente' if j else 'la constante')+' est statistiquement (ou significativement) '+{'bilateral':'différente de','gauche':'inférieure à','droite':'supérieure à'}[alt]+' '+plain(null)+'.')
        elif page==PAGES[5]:
            d=f(1,df); z=sce/se2; q=d.ppf(1-alpha); p=d.sf(z); st.latex(r'\begin{cases}H_0:\beta_1=0\\H_1:\beta_1\ne0\end{cases}'); equations(rf'F&=\frac{{SCE/1}}{{SCR/(n-2)}}\sim F_{{1,{df}}}\quad(\text{{sous }}H_0)',rf'F_{{obs}}&\approx\frac{{{fmt(sce)}}}{{{fmt(scr)}/{df}}}\approx {fmt(z)}'); st.latex(rf'F_{{1,{df}}}^{{1-\alpha}}\approx {fmt(q)},\quad P(F>F_{{obs}})\approx {fmt(p,6)}'); grid=np.linspace(.0001,max(d.ppf(.995),min(z*1.1, d.ppf(.9999))),1200); fig=go.Figure(go.Scatter(x=grid,y=d.pdf(grid),name='Fisher')); g=grid[grid>=q]; fig.add_trace(go.Scatter(x=g,y=d.pdf(g),fill='tozeroy',name='Région de rejet')); fig.add_vline(x=q,line_dash='dash'); st.plotly_chart(layout(fig,'F','Densité'),use_container_width=True); st.write(('On rejette' if p<alpha else 'On ne rejette pas')+f' H₀ au seuil de {percent(alpha)}.'); st.write('Le modèle est statistiquement significatif.' if p<alpha else 'La significativité globale du modèle n’est pas établie.')
            with st.expander('Démonstration : F = T²',expanded=True): equations(r'F&=\frac{SCE}{s_e^2}=\frac{b_1^2S_{xx}}{s_e^2}',r'&=\frac{b_1^2}{s_{b_1}^2}=t_{b_1}^2'); st.latex(rf'F_{{obs}}\approx {fmt(z)},\qquad t_{{b_1}}\approx {fmt(b1/r["se1"])}')
        else:
            q=t(df).ppf(1-alpha/2); st.latex(rf't_{{1-\alpha/2;n-2}}=t_{{{fmt(1-alpha/2)};{df}}}\approx {fmt(q)}'); fig=go.Figure()
            for j in [0,1]:
                b,se=r[f'b{j}'],r[f'se{j}']; lo,hi=b-q*se,b+q*se; equations(rf'IC_{{{fmt(100*(1-alpha))}\%}}(\beta_{j})&=[b_{j}-qs_{{b_{j}}};b_{j}+qs_{{b_{j}}}]',rf'&\approx[{fmt(b)}-{fmt(q)}({fmt(se,6)});{fmt(b)}+{fmt(q)}({fmt(se,6)})]',rf'&\approx[{fmt(lo)};{fmt(hi)}]'); fig.add_trace(go.Scatter(x=[lo,b,hi],y=[f'β{j}']*3,mode='lines+markers',name=f'β{j}'))
            st.plotly_chart(layout(fig,'Coefficient',height=260),use_container_width=True)
            with st.expander('Intervalle de confiance de la variance des erreurs'):
                l,h=chi2(df).ppf([alpha/2,1-alpha/2]); st.latex(r'\frac{(n-2)s_e^2}{\sigma^2}\sim\chi^2_{n-2}'); equations(r'IC(\sigma^2)&=[\frac{SCR}{\chi^2_{1-\alpha/2;n-2}};\frac{SCR}{\chi^2_{\alpha/2;n-2}}]',rf'&\approx[\frac{{{fmt(scr)}}}{{{fmt(h)}}};\frac{{{fmt(scr)}}}{{{fmt(l)}}}]',rf'&\approx[{fmt(scr/h)};{fmt(scr/l)}]')
