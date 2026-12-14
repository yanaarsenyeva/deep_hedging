from pathlib import Path
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
O=Path('output')
def read(k): return pd.read_csv(O/(k+'.csv'))
t=read('test')
s=read('scores')
a=read('annual')
keys=['Delta','Fixed','Full50','Full99']
colors=['#354a72','#00846e','#c24a28','#8551a2']
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#98aabb','text.color':'#19354a','font.size':10})
def finish(f,key):
    path=O/(key+'.png')
    f.savefig(path,dpi=180,bbox_inches='tight')
    plt.close(f)
    return '<img alt="'+key+'" src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'">'
f,(l,r)=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
for k,c in zip(keys,colors):
    z=t[k].sort_values().values
    l.hist(z,bins=np.linspace(-1.5,1.5,46),histtype='step',color=c,label=k,lw=1.6)
    r.plot(np.arange(1,75)*100/len(z),-z[:74],color=c,lw=1.7)
l.legend(frameon=False)
l.set(title='Net P&L · central range',xlabel='P&L per $100 of SPY',ylabel='Trades')
r.set(title='Losses in the worst 5%',xlabel='Percentile from worst outcome (%)',ylabel='Loss per $100 of SPY')
dist=finish(f,'losses')
f,(l,r)=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
for k,c in zip(keys,colors):
    g=a[a.strategy==k]
    l.plot(g.year,g.ES50,'o-',color=c,label=k)
    g=s[s.strategy==k]
    r.plot(g.bp,g.ES50,'o-',color=c)
l.legend(frameon=False,ncol=2)
l.set(title='Risk by signal year',ylabel='CVaR 50%',xticks=range(2020,2026))
r.set(title='Cost sensitivity',xlabel='One-way stock cost (bp)',ylabel='CVaR 50%',xticks=[0,1,5,10])
reg=finish(f,'stability')
f,(l,r)=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
l.scatter(t.delta_signal,t.nn_signal,s=9,c=t.IV,cmap='viridis',alpha=.6)
l.plot([0,1],[0,1],'--',color='gray')
l.set(xlabel='Vendor delta',ylabel='Full50 position',title='Initial hedge · color shows IV')
f.colorbar(l.collections[0],ax=l)
g=t.groupby(pd.qcut(t.IV,4),observed=True)[['delta_signal','nn_signal']].mean()
for col,c,k in zip(g.columns,[colors[0],colors[2]],['Delta','Full50']):r.plot(range(1,5),g[col],'o-',label=k,color=c)
r.set(xticks=[1,2,3,4],xlabel='Entry IV quartile (low to high)',ylabel='Mean shares per option unit',title='Position by implied volatility')
r.legend(frameon=False)
pol=finish(f,'positions')
def table(d): return d.to_html(index=False,border=0,float_format=lambda x:f'{x:.4f}')
html="""<!doctype html><meta charset=utf-8><meta name="viewport" content="width=device-width, initial-scale=1"><title>SPY | Deep Hedging</title>
<style>body{max-width:920px;margin:4% auto;padding:0 4%;font:17px/1.53 system-ui;color:#19354a}h1{line-height:1.13}h2,b,a{color:#007165}aside{padding:17px;background:#edf7f4}img{width:100%;margin-top:14px}table{width:100%;border-collapse:collapse;font-size:clamp(10px,2vw,15px)}td,th{padding:6px 2px;text-align:right;border-bottom:1px solid #ccdadd}td:first-child,th:first-child{text-align:left}@media print{body{font-size:12px}section{break-before:page}}</style>
<b>SPY OPTIONS　 /　 EMPIRICAL DEEP HEDGING　 /　 2020–2025</b>
<h1>Лучше ли сеть защищает продавца опциона от крупных убытков?</h1>
<aside>Обучение на худшем 1% исходов снизило CVaR 99% сети на 43,1% относительно обучения на худшей половине. В той же выборке простая зона вокруг дельты дала ещё меньший хвостовой убыток. Преимущество сети над дельтой подтвердить не удалось.</aside>
<h2>01　Результаты на отложенных данных</h2>
<p>1 472 сделки по 1 336 контрактам. Первый сигнал 02.01.2020, последний выход 12.12.2025. Все значения на $100 начальной стоимости SPY. Опцион продан по bid и выкуплен по ask. Здесь комиссия по SPY равна нулю. Mean — средний P&L, SD — его разброс, MAE — средний модуль P&L. ES и CVaR обозначают один показатель. Чем ниже ES, тем лучше.</p>"""+table(s[s.bp==0][['strategy','mean','sd','MAE','ES50','ES99']])+dist+"""
<p>Basic использует логарифм отношения цены к страйку, срок и волатильность за последние 21 сессию. Full добавляет IV и Gamma × SPY. Число обозначает уровень CVaR при обучении. Delta следует дельте поставщика данных. Fixed оставляет позицию внутри зоны Δ ± 0,03, иначе сдвигает её до ближайшей границы.</p>
<p>CVaR 50% — средний убыток по худшей половине сделок. В CVaR 99% входят 14 худших наблюдений и 0,72 веса следующего. Эти сделки могут приходиться на одни и те же даты. Средний P&L не измеряет доходность портфеля.</p>
<section><h2>02　В какие годы изменился результат?</h2>"""+reg+"""
<p>В 2020 году CVaR 50% составил 0,8863 у Full50 и 0,5130 у Delta. За 2021–2025 годы разрыв сокращается до 0,0086. Среди 124 сделок без пересечения окон порядок сохраняется — 0,1886 у Fixed, 0,1935 у Delta и 0,2364 у Full50. Это проверка чувствительности к выборке.</p>
<p><b>Издержки.</b> В сценарии 10 б.п. за каждую сторону сделки по SPY фиксированная зона ±0,05 снижает оборот на 18,7% относительно Delta. Спреды опционов учтены во всех сценариях. Комиссии по акциям — параметры анализа, их нет в архиве. Сети остаются фиксированными, ширину зоны подбираем заново на 2019 год для каждого сценария.</p>
<p><b>Неопределённость.</b> Ниже разность CVaR 50% базовой стратегии и Full50. Положительное значение в пользу сети. Для парных наблюдений рассчитаны приближённые 95% интервалы с поправкой Newey–West, лаг 21, веса Бартлетта. Используем разности функций влияния ES, чтобы учесть перекрывающиеся окна без создания новых траекторий.</p>"""+table(read('intervals').query('bp==0 and lag==21')[['baseline','gap','low','high']])+"""
<p>Добавление IV и Gamma уменьшило CVaR 50% на 10,5% относительно Basic50. При лаге 42 интервал включает ноль. Вывод чувствителен к длине лага. Нет поправки на множественные сравнения или повторное обучение. Для ES99 статистическую значимость не заявляем.</p></section>
<section><h2>03　Какие позиции выбирает сеть?</h2>"""+pol+"""
<p>При переходе от нижнего квартиля IV к верхнему средняя начальная позиция Full50 выросла с 0,513 до 0,552. Связь описательная, одновременно менялись и другие признаки. Пунктир показывает совпадение с дельтой.</p>
<h2>Данные и воспроизводимость</h2>
<p>Источник — предоставленный real_sample.zip из <a href="https://github.com/waterscep/sks-options-dataset-hist">исторической базы SPY</a>. Из 12 340 771 записей по коллам одна не сопоставилась с SPY. В отобранных 201 109 котировках все spot совпали с close. 3 769 сигналов, 3 055 уникальных контрактов. До отбора использованы положительные bid и объём, срок 25–35 дней, отклонение страйка до 2%. Приоритет у срока ближе к 30 дням, затем у ближайшего страйка и меньшего спреда.</p>
<p>Исключены 322 сигнала 2008–2010 годов из-за частого значения IV 0,01488, 22 пересечения границ выборок, 11 незавершённых окон, 8 проблем с котировками и 33 с признаками. Удаление неполных окон может смещать оценку. Обучение 2011–2018 (1 681), валидация 2019 (220), тест 2020–2025 (1 472). Одна сделка на каждый доступный день сигнала. Вход на следующем закрытии, выход через 10 сессий до истечения опциона. Хедж меняется ежедневно по вчерашней информации. В P&L входят премия минус выкуп, прибыль по SPY, дивиденды и издержки открытия, ребалансировок и закрытия. Ставка финансирования нулевая. Досрочное исполнение, глубина рынка и рассинхронизация закрытия не моделируются.</p>
<p>Адаптация <a href="https://arxiv.org/abs/1802.03042">Buehler et al., Deep Hedging</a>. Сеть напрямую выбирает долю SPY от 0 до 1. Два слоя по 8 tanh, сигмоидный выход, общие веса по датам. Adam, шаг 0,012, 300 эпох, два старта. Выбор каждые 10 эпох по CVaR валидации. Для Fixed сетка 0–0,20 с шагом 0,01 по CVaR 50%. Веса обучаются на исторических окнах. В отличие от §5.2 нет свопа на дисперсию, закрытие до экспирации, используются рыночные котировки и греческие коэффициенты поставщика. Цены для сопоставления с Heston не оценивались.</p>
<aside>We adapted Deep Hedging to observed SPY option quotes. Training for the worst one percent reduced the neural hedge’s tail loss by 43%, but a simple fixed band achieved a lower test loss. Overlapping positions and the small number of extreme outcomes limit the strength of this comparison.</aside></section>"""
Path('Report.html').write_text(html,encoding='utf8')
