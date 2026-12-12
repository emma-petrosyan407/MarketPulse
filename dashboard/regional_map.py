"""State-level geography; official IBGE simplified boundaries, local cache."""
import json
from pathlib import Path
from urllib.request import urlopen, Request
import pandas as pd
import plotly.express as px

ASSET = Path(__file__).resolve().parent / 'assets' / 'brazil_states.geojson'
URL = 'https://servicodados.ibge.gov.br/api/v3/malhas/paises/BR?intrarregiao=UF&formato=application/vnd.geo+json&qualidade=minima'
CODES = dict(zip('11 12 13 14 15 16 17 21 22 23 24 25 26 27 28 29 31 32 33 35 41 42 43 50 51 52 53'.split(), 'RO AC AM RR PA AP TO MA PI CE RN PB PE AL SE BA MG ES RJ SP PR SC RS MS MT GO DF'.split()))
METRICS = {'Orders':'orders','Matched GMV (BRL)':'matched_gmv_brl','Late SLA (%)':'late_pct'}


def normalize_geo(raw):
    if raw.get('type') != 'FeatureCollection': raise ValueError('Expected GeoJSON FeatureCollection')
    seen=set(); features=[]
    for f in raw['features']:
        p=f['properties']; code=str(p.get('codarea','')); uf=CODES.get(code)
        if uf is None or uf in seen: raise ValueError(f'Unexpected or repeated IBGE code: {code}')
        g=f['geometry']
        if g['type'] not in ('Polygon','MultiPolygon') or not g['coordinates']: raise ValueError(f'Invalid geometry: {uf}')
        seen.add(uf);features.append({'type':'Feature','properties':{'uf':uf,'codarea':code},'geometry':g})
    if seen!=set(CODES.values()): raise ValueError('Expected all 27 federal units')
    return {'type':'FeatureCollection','features':features}


def fetch_boundaries():
    with urlopen(Request(URL,headers={'User-Agent':'MarketPulse research/0.5'}),timeout=20) as r:
        data=r.read(5_000_001)
    if len(data)>5_000_000: raise ValueError('Unexpectedly large boundary file')
    raw=json.loads(data); normalized=normalize_geo(raw)
    ASSET.parent.mkdir(parents=True,exist_ok=True)
    temp=ASSET.with_suffix('.tmp');temp.write_text(json.dumps(normalized,ensure_ascii=False),encoding='utf-8');temp.replace(ASSET)
    return len(normalized['features'])


def map_frame(frame, minimum):
    z=frame.copy();z['customer_state']=z.customer_state.astype(str).str.upper().str.strip()
    z=z[z.customer_state.isin(CODES.values())].copy()
    if z.customer_state.duplicated().any(): raise ValueError('Duplicate buyer-state rows')
    for col in ('orders','sla_orders','late_orders','matched_gmv_brl'):
        z[col]=pd.to_numeric(z[col],errors='raise')
    if not ((z.late_orders>=0)&(z.late_orders<=z.sla_orders)&(z.sla_orders<=z.orders)).all(): raise ValueError('State counts do not reconcile')
    z['late_pct']=100*z.late_orders/z.sla_orders.where(z.sla_orders.ge(max(1,minimum)))
    return z


def build_map(frame, geo, metric, minimum):
    z=map_frame(frame,minimum); col=METRICS[metric]
    # Use one outline trace for all 27 UFs so unselected/no-data states remain visible.
    import plotly.graph_objects as go
    fig=go.Figure(go.Choropleth(geojson=geo,locations=list(CODES.values()),featureidkey='properties.uf',z=[0]*27,colorscale=[[0,'#ADB9C8'],[1,'#ADB9C8']],showscale=False,hoverinfo='skip',marker_line_color='#63748B',marker_line_width=.6))
    active=z[z[col].notna()]
    if not active.empty:
        layer=px.choropleth(active,geojson=geo,locations='customer_state',featureidkey='properties.uf',color=col,hover_name='customer_state',hover_data={'orders':':,.0f','sla_orders':':,.0f','late_orders':':,.0f','matched_gmv_brl':':,.0f','late_pct':':.2f'},color_continuous_scale='Oranges' if col=='late_pct' else 'Teal',labels={col:metric,'late_pct':'Late SLA (%)'})
        fig.add_trace(layer.data[0]);fig.update_layout(coloraxis=layer.layout.coloraxis)
        fig.update_traces(marker_line_width=.65,selector=dict(type='choropleth'))
    fig.update_geos(fitbounds='locations',visible=False,bgcolor='rgba(0,0,0,0)',projection_type='mercator')
    return fig


if __name__=='__main__':
    try:
        print(f'IBGE boundaries: {fetch_boundaries()}/27 federal units saved')
    except Exception as e:
        print(f'Boundary download unavailable: {type(e).__name__}: {e}. Existing charts remain available.')
