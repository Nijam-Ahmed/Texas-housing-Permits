"""Build the interactive dashboard content from the CSV and figures produced by analyze.py.

Inputs: output/accuracy.csv and four PNG figures. Outputs: dashboard/panel.md (included by
Quarto), and docs/index.html (standalone offline preview). Re-run after analyze.py.
"""
from pathlib import Path
from html import escape
import base64
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'output'

def img(name, label):
    """Embed the saved figure so the page also works without internet access."""
    data=base64.b64encode((OUT/(name+'.png')).read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{data}" alt="{escape(label)}"><figcaption>{escape(label)}</figcaption></figure>'

def build():
    """Write an accessible accuracy selector and figures shared by both dashboard views."""
    table=pd.read_csv(OUT/'accuracy.csv')
    info=pd.read_csv(OUT/'diagnostics.csv').query('end=="2024-12"')[['model','AR','LB12','LB24']]
    cols=['model','RMSE','MAE','bias','coverage']
    data={k:g[cols].round(4).to_dict('records') for k,g in table.groupby('period',sort=False)}
    options=''.join(f'<option>{escape(str(k))}</option>' for k in data)
    html='''<style>
    .permits{font:16px/1.5 system-ui,sans-serif;color:#172e40;margin:0 auto;max-width:850px;padding:18px}
    .permits table{width:100%;border-collapse:collapse;margin:1rem 0}
    .permits td,.permits th{padding:.5em;text-align:right;border-bottom:1px solid #bccbd0}
    .permits td:first-child,.permits th:first-child{text-align:left}
    .permits img{max-width:100%}.permits figure{margin:1rem 0 2rem}
    .permits figcaption{font-size:.93em}.permits select{font:inherit;padding:.3em}
    </style><section class="permits"><h2>Forecast accuracy</h2>
    <p>One-month-ahead forecasts for 2015–2025. Choose “2025 fixed” for predictions made in December 2024.
    Errors and interval widths are measured in housing units. Lower RMSE and MAE indicate closer forecasts.</p>
    <label for="period">Forecast period </label><select id="period">''' + options + '''</select>
    <table><thead><tr><th>Model</th><th>RMSE</th><th>MAE</th><th>Mean error</th><th>95% coverage</th></tr></thead><tbody id="accuracy"></tbody></table>
    <h2>Texas permits and changes in trend</h2>'''
    html+=img('raw_trend','Monthly permits, fitted trends and three retrospective break dates.')
    html+=img('differences','Changes in logged permits after ordinary and combined differencing.')
    html+='<h2>Model diagnostics</h2><p>December 2024 fits. LB12 and LB24 are Ljung–Box p-values for remaining error correlation at 12 and 24 months.</p>'
    html+=info.round(4).to_html(index=False,border=0)
    html+='<h2>Forecasts and annual errors</h2>'+img('annual_errors','Year-by-year RMSE for each forecasting rule.')
    html+=img('forecast_2025','Actual and predicted housing units during 2025.')
    html+='<p>Source: U.S. Census Bureau, series TXBPPRIV, via FRED. Calculations use the saved January 2000–December 2025 sample.</p>'
    html+='''<script>
    (() => {
      const values=DATA, select=document.getElementById('period'), body=document.getElementById('accuracy');
      const fmt=(n)=>Number(n).toLocaleString('en-US',{maximumFractionDigits:2,minimumFractionDigits:2});
      function draw(){
        body.replaceChildren();
        for(const row of values[select.value]){
          const tr=body.insertRow();
          for(const item of [row.model,fmt(row.RMSE),fmt(row.MAE),fmt(row.bias),fmt(100*row.coverage)+'%']){
            tr.insertCell().textContent=item;
          }
        }
      }
      select.addEventListener('change',draw);draw();
    })();</script></section>'''.replace('DATA',json.dumps(data))
    (ROOT/'dashboard/panel.md').write_text('```{=html}\n'+html+'\n```\n')
    (ROOT/'docs').mkdir(exist_ok=True)
    (ROOT/'docs/index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Texas housing permits</title><h1 style="max-width:850px;margin:30px auto;font: bold 30px system-ui">Forecasting monthly Texas housing permits</h1>'+html+'</html>')

if __name__=='__main__':
    build()
