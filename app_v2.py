import io
import hashlib
from pathlib import Path
import zipfile
import pandas as pd
import streamlit as st
import plotly.express as px

st.set_page_config(page_title='Walmart Sales Forecasting', page_icon='📈', layout='wide')

NAVY = '#183153'
TEAL = '#148F89'
PALETTE = [NAVY, TEAL, '#6C83A5', '#E5A65A', '#7A69A6', '#DB7680']

st.markdown('''
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], [data-testid="stAppViewContainer"], [data-testid="stSidebar"] {
  font-family: 'Inter', Arial, sans-serif;
}
[data-testid="stAppViewContainer"] { background-color: #F5F7FA; }
[data-testid="stHeader"] { background-color: rgba(245,247,250,0.92); }
[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E5EAF0; }
.block-container { max-width: 1380px; padding-top: 2rem; padding-bottom: 3rem; }
h1, h2, h3 { color: #183153 !important; font-weight: 750 !important; letter-spacing: -0.025em; }
h1 { font-size: 2.15rem !important; line-height: 1.3 !important; }
h2, h3 { margin-top: 1.2rem !important; }
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E4EAF1;
  border-radius: 12px; padding: 17px 20px;
  box-shadow: 0 3px 12px rgba(24,49,83,0.035);
}
[data-testid="stMetricLabel"] { color: #66788C; font-weight: 500; }
[data-testid="stMetricValue"] { color: #183153; font-weight: 750; }
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
  background: #FFFFFF; border: 1px solid #E4EAF1;
  border-radius: 12px; padding: 9px;
}
.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: #183153; border-color: #183153; color: white;
}
.stButton > button, .stDownloadButton > button { border-radius: 8px; font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding: 6px 0; }
/* Reserve enough vertical space so the small header cannot be clipped. */
.dashboard-kicker {
  display: block;
  color: #148F89;
  font-size: 0.75rem;
  font-weight: 800;
  letter-spacing: 0.13em;
  line-height: 1.8;
  padding: 10px 0 6px;
  margin: 0 0 12px;
  height: auto;
  overflow: visible;
}
/* Streamlit may wrap HTML in a text container with its own clipping rules. */
[data-testid="stMarkdownContainer"]:has(.dashboard-kicker) {
  overflow: visible !important;
  line-height: normal;
}
.dashboard-subtitle { color: #65768B; font-size: 0.98rem; line-height: 1.6; margin-top: 0; margin-bottom: 22px; }
.section-note { color: #65768B; font-size: .9rem; margin-bottom: 12px; }
</style>
''', unsafe_allow_html=True)


def show_chart(fig):
    fig.update_layout(
        template='plotly_white',
        font=dict(family='Inter, Arial, sans-serif', color=NAVY, size=12),
        title=dict(font=dict(size=17, color=NAVY)),
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        margin=dict(l=24, r=24, t=62, b=28),
        legend=dict(title_text='', bgcolor='rgba(0,0,0,0)'),
        hoverlabel=dict(font_family='Inter, Arial, sans-serif'),
    )
    fig.update_xaxes(showgrid=False, linecolor='#DDE5EE')
    fig.update_yaxes(gridcolor='#EDF1F5', zerolinecolor='#DDE5EE')
    st.plotly_chart(fig, use_container_width=True)


st.markdown('<div class="dashboard-kicker">RETAIL ANALYTICS · DECISION SUPPORT</div>', unsafe_allow_html=True)
st.title('Walmart Sales Forecasting & Decision Support')
st.markdown('<div class="dashboard-subtitle">Historical M5 evaluation and a reusable 28-day forecasting prototype</div>', unsafe_allow_html=True)

@st.cache_data
def read_step2():
    # Final evaluation: use the same five-model dataset as Business Insights.
    path = Path(__file__).resolve().parent / 'data' / 'member4_results.zip'
    with zipfile.ZipFile(path) as z:
        pred = pd.read_csv(z.open('backtest_predictions.csv'), parse_dates=['date'])
        scores = pd.read_csv(z.open('overall.csv'))
    pred = pred.loc[pred['period'].isin(['validation', 'test'])].copy()
    scores = scores[['model', 'period', 'MAE', 'RMSE', 'WAPE_pct', 'Bias_pct']].rename(columns={'WAPE_pct': 'WAPE_%', 'Bias_pct': 'Bias_%'})
    return pred, scores

@st.cache_data
def read_step3():
    with zipfile.ZipFile('data/walmart_member3_integrated_results.zip') as z:
        ablation = pd.read_csv(z.open('member3_ablation_scores.csv'))
        backtest = pd.read_csv(z.open('member3_robustness_summary.csv'))
    return ablation, backtest

st.sidebar.markdown('### Dashboard navigation')
page = st.sidebar.radio('Explore', ['Model comparison', 'Historical forecast explorer', 'Pricing & calendar analysis', 'Business insights', 'Upload & forecast'])
st.sidebar.caption('Walmart M5 · Forecasting research')

if page == 'Model comparison':
    st.subheader('Model Comparison')
    st.markdown('<div class="section-note">Compare forecasting performance across models and evaluation periods.</div>', unsafe_allow_html=True)
    _, scores = read_step2()
    st.dataframe(scores.round(2), use_container_width=True, hide_index=True)
    if {'model','WAPE_%','period'}.issubset(scores.columns):
        fig = px.bar(scores, x='model', y='WAPE_%', color='period', barmode='group',
                     title='WAPE by Model and Period', color_discrete_sequence=PALETTE,
                     labels={'model':'Forecasting model', 'WAPE_%':'WAPE (%)', 'period':'Period'})
        show_chart(fig)
    st.info('These are historical evaluation results, not live 2026 forecasts.')

elif page == 'Historical forecast explorer':
    st.subheader('Actual vs. Predicted Sales')
    st.markdown('<div class="section-note">Explore forecast accuracy for an individual store and product category.</div>', unsafe_allow_html=True)
    pred, _ = read_step2()
    c1,c2,c3,c4 = st.columns(4)
    with c1: period = st.selectbox('Period', sorted(pred.period.unique()))
    with c2: model = st.selectbox('Model', sorted(pred.model.unique()))
    with c3: store = st.selectbox('Store', sorted(pred.store_id.unique()))
    with c4: cat = st.selectbox('Category', sorted(pred.cat_id.unique()))
    subset = pred[(pred.period==period)&(pred.model==model)&(pred.store_id==store)&(pred.cat_id==cat)].sort_values('date')
    plot = subset.melt(id_vars='date',value_vars=['actual','forecast'],var_name='Series',value_name='Units')
    fig = px.line(plot,x='date',y='Units',color='Series',
                  title=f'{store} / {cat} — {model} ({period})',
                  color_discrete_map={'actual': NAVY, 'forecast': TEAL},
                  labels={'date':'Date', 'Units':'Units sold'})
    fig.update_traces(line=dict(width=2.5))
    show_chart(fig)
    if subset.actual.abs().sum()>0:
        wape = 100*(subset.actual-subset.forecast).abs().sum()/subset.actual.abs().sum()
        st.metric('Selected series WAPE',f'{wape:.2f}%')
    st.download_button('Download selected predictions',subset.to_csv(index=False),'historical_predictions.csv','text/csv')

elif page == 'Pricing & calendar analysis':
    st.subheader('Feature Impact Analysis')
    st.markdown('<div class="section-note">Evaluate how pricing and calendar information relate to forecast performance.</div>', unsafe_allow_html=True)
    ablation, backtest = read_step3()
    st.dataframe(ablation,use_container_width=True,hide_index=True)
    st.subheader('Historical Robustness Summary')
    st.dataframe(backtest,use_container_width=True,hide_index=True)
    st.caption('Feature importance and historical associations do not establish causal effects.')

elif page == 'Business insights':
    st.subheader('Business Insights')
    st.caption('Historical M5 evaluation; these results do not measure the uploaded-data forecasting prototype.')
    path = Path(__file__).resolve().parent / 'data' / 'member4_results.zip'
    if not path.exists():
        st.error('Upload member4_results.zip to the data folder in GitHub.')
        st.stop()
    with zipfile.ZipFile(path) as z:
        tables = {name: pd.read_csv(z.open(name + '.csv')) for name in ['overall','robustness','series_test','store_test','category_test','strategy_comparison']}
    overall = tables['overall'].query("period == 'test'").sort_values('WAPE_pct')
    best = overall.iloc[0]
    c1,c2,c3 = st.columns(3)
    c1.metric('Best test WAPE',f"{best.WAPE_pct:.2f}%")
    c2.metric('Best model',best.model)
    c3.metric('Forecast bias',f"{best.Bias_pct:+.2f}%")
    st.subheader('Final model comparison')
    show_chart(px.bar(overall, x='model', y='WAPE_pct', title='Test WAPE (%)', text_auto='.2f', color_discrete_sequence=PALETTE))
    st.dataframe(overall[['model','MAE','RMSE','WAPE_pct','Bias_pct']].round(2), hide_index=True)
    st.subheader('Historical model stability')
    robust = tables['robustness'].sort_values('mean')
    show_chart(px.bar(robust, x='model', y='mean', title='Mean historical-window WAPE (%)', text_auto='.2f', color_discrete_sequence=PALETTE))
    st.caption('Historical windows may overlap; results are not independent tests.')
    st.subheader('Store and category performance')
    model = st.selectbox('Evaluation model', sorted(overall.model.unique()), index=sorted(overall.model.unique()).index('LightGBM'))
    for key, field in [('store_test','store_id'), ('category_test','cat_id')]:
        part = tables[key].query('model == @model').sort_values('WAPE_pct', ascending=False)
        show_chart(px.bar(part, x=field, y='WAPE_pct', color='Bias_pct', title=f'{model}: WAPE and bias by {field}', text_auto='.2f', color_discrete_sequence=PALETTE))
    series = tables['series_test'].query('model == @model').sort_values('WAPE_pct', ascending=False)
    matrix = series.pivot(index='cat_id',columns='store_id',values='WAPE_pct')
    show_chart(px.imshow(matrix, text_auto='.1f', color_continuous_scale=['#F5F7FA', '#148F89', '#183153'], aspect='auto', title='Store × category error heatmap (%)'))
    st.write('Highest relative forecast errors')
    st.dataframe(series[['store_id','cat_id','WAPE_pct','Bias_pct','absolute_error_units']].round(2), hide_index=True)
    st.caption('Positive bias indicates overforecasting; negative bias indicates underforecasting. Consider both relative and absolute errors when prioritizing inventory reviews.')
    st.subheader('Forecasting strategy comparison')
    strategy = tables['strategy_comparison']
    show_chart(px.bar(strategy, x='strategy', y='WAPE_pct', text_auto='.2f', color_discrete_sequence=PALETTE))
    st.dataframe(strategy[['strategy','WAPE_pct','Bias_pct','MAE','RMSE']].round(2), hide_index=True)
    st.info('Use historical accuracy and bias to prioritize inventory review. These results do not quantify actual stockouts or inventory costs.')
else:
    try:
        from forecast_engine import forecast_next_28, validate_recent_28
    except ImportError as exc:
        st.error(f"Forecast engine import failed: {exc}. Update forecast_engine.py and reboot the app.")
        st.stop()
    st.subheader('Upload Sales Data & Forecast')
    st.write('Upload a CSV containing **date, store_id, cat_id, units_sold**, with at least **528 consecutive daily observations per series** to enable validation and forecasting, and a common last date.')
    st.warning('This prototype retrains a **Sales Only** LightGBM. The validation metrics are from the uploaded data, not a guarantee of future accuracy.')
    template = pd.DataFrame({'date':['2025-01-01','2025-01-02'],'store_id':['CA_1','CA_1'],'cat_id':['FOODS','FOODS'],'units_sold':[1200,1250]})
    st.download_button('Download CSV format example (not enough rows to train)',template.to_csv(index=False),'sales_format_example.csv','text/csv')
    uploaded = st.file_uploader('Upload sales history',type=['csv'])
    upload_key = hashlib.sha256(uploaded.getvalue()).hexdigest() if uploaded is not None else None
    if st.session_state.get('upload_key') != upload_key:
        for key in ['forecast_result','forecast_info','validation_rows','validation_metrics']:
            st.session_state.pop(key, None)
        st.session_state['upload_key'] = upload_key
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.write('Preview of uploaded data')
            st.dataframe(df.head(),use_container_width=True,hide_index=True)
            if st.button('Generate 28-day forecast',type='primary'):
                with st.spinner('Validating data, training LightGBM, forecasting…'):
                    validation_rows, validation_metrics = validate_recent_28(df)
                    result, info = forecast_next_28(df)
                st.session_state['validation_rows'] = validation_rows
                st.session_state['validation_metrics'] = validation_metrics
                st.session_state['forecast_result'] = result
                st.session_state['forecast_info'] = info
        except Exception as exc:
            st.error(f'Could not read uploaded CSV: {exc}')
    if 'forecast_result' in st.session_state:
        result = st.session_state['forecast_result']
        info = st.session_state['forecast_info']
        st.success(f"Forecast generated for {info['series']} series using {info['training_rows']:,} training rows; cutoff {info['cutoff']}.")
        metrics = st.session_state.get('validation_metrics')
        validation = st.session_state.get('validation_rows')
        if metrics is not None and validation is not None:
            st.subheader('Recent Historical Validation')
            st.caption(f"Holdout: {metrics['holdout_start']} to {metrics['holdout_end']}. The model was trained only on earlier data.")
            m1,m2,m3 = st.columns(3)
            m1.metric('Holdout WAPE', f"{metrics['wape_pct']:.2f}%" if metrics['wape_pct'] is not None else 'N/A (zero actual sales)')
            m2.metric('Holdout MAE (units/day/series)', f"{metrics['mae']:,.1f}")
            m3.metric('Forecast Bias (units/day/series)', f"{metrics['forecast_bias_units']:+,.1f}")
            st.caption('Bias = forecast minus actual. Positive means overforecasting. One 28-day holdout is only an initial accuracy check.')
            st.download_button('Download validation predictions', validation.to_csv(index=False), 'recent_validation_predictions.csv', 'text/csv')
        st.subheader('Future 28-Day Forecast')
        c1,c2 = st.columns(2)
        with c1: store = st.selectbox('Forecast store',sorted(result.store_id.unique()))
        with c2: cat = st.selectbox('Forecast category',sorted(result.cat_id.unique()))
        chosen = result[(result.store_id==store)&(result.cat_id==cat)]
        st.metric('28-day predicted units',f"{chosen.forecast_units.sum():,.0f}")
        fig = px.line(chosen,x='date',y='forecast_units',title=f'Next 28 Days — {store} / {cat}',
                      color_discrete_sequence=[TEAL],
                      labels={'date':'Date','forecast_units':'Forecast units'})
        fig.update_traces(line=dict(width=3))
        show_chart(fig)
        st.download_button('Download all forecast predictions',result.to_csv(index=False),'next_28_day_forecast.csv','text/csv')
        st.caption('Actual future sales are not available at forecast time; WAPE can only be calculated after those sales occur.')
