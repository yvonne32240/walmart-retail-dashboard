import io
import zipfile
import pandas as pd
import streamlit as st
import plotly.express as px
from pathlib import Path
import hashlib

DATA = Path(__file__).resolve().parent / "data"

st.set_page_config(page_title='Walmart Sales Forecasting', page_icon='📈', layout='wide')
st.title('Walmart Sales Forecasting & Decision Support')
st.caption('Historical M5 evaluation + reusable 28-day forecasting prototype')

@st.cache_data
def read_step2():
    with zipfile.ZipFile(DATA / 'walmart_member2_results.zip') as z:
        pred = pd.read_csv(z.open('05_Forecasts/member2_predictions.csv'), parse_dates=['date'])
        scores = pd.read_csv(z.open('05_Forecasts/member2_preliminary_scores.csv'))
    return pred, scores

@st.cache_data
def read_step3():
    with zipfile.ZipFile(DATA / 'walmart_member3_integrated_results.zip') as z:
        ablation = pd.read_csv(z.open('member3_ablation_scores.csv'))
        backtest = pd.read_csv(z.open('member3_robustness_summary.csv'))
    return ablation, backtest

page = st.sidebar.radio('Explore', ['Model comparison', 'Historical forecast explorer', 'Pricing & calendar analysis', 'Business insights', 'Upload & forecast'])
if page == 'Model comparison':
    st.subheader('Model Comparison')
    _, scores = read_step2()
    st.dataframe(scores, use_container_width=True, hide_index=True)
    if {'model','WAPE_%','period'}.issubset(scores.columns):
        st.plotly_chart(px.bar(scores, x='model', y='WAPE_%', color='period', barmode='group', title='WAPE by model and period'), use_container_width=True)
    st.info('These are historical evaluation results, not live 2026 forecasts.')
elif page == 'Historical forecast explorer':
    st.subheader('Actual vs. Predicted Sales')
    pred, _ = read_step2()
    c1,c2,c3,c4 = st.columns(4)
    with c1: period = st.selectbox('Period', sorted(pred.period.unique()))
    with c2: model = st.selectbox('Model', sorted(pred.model.unique()))
    with c3: store = st.selectbox('Store', sorted(pred.store_id.unique()))
    with c4: cat = st.selectbox('Category', sorted(pred.cat_id.unique()))
    subset = pred[(pred.period==period)&(pred.model==model)&(pred.store_id==store)&(pred.cat_id==cat)].sort_values('date')
    plot = subset.melt(id_vars='date',value_vars=['actual','forecast'],var_name='Series',value_name='Units')
    st.plotly_chart(px.line(plot,x='date',y='Units',color='Series',title=f'{store} / {cat} — {model} ({period})'),use_container_width=True)
    if subset.actual.abs().sum()>0:
        wape = 100*(subset.actual-subset.forecast).abs().sum()/subset.actual.abs().sum()
        st.metric('Selected series WAPE',f'{wape:.2f}%')
    st.download_button('Download selected predictions',subset.to_csv(index=False),'historical_predictions.csv','text/csv')
elif page == 'Pricing & calendar analysis':
    st.subheader('Feature Impact Analysis')
    ablation, backtest = read_step3()
    st.dataframe(ablation,use_container_width=True,hide_index=True)
    st.subheader('Historical robustness summary')
    st.dataframe(backtest,use_container_width=True,hide_index=True)
    st.caption('Feature importance and historical associations do not establish causal effects.')
elif page == 'Business insights':
    st.subheader('Business Insights')
    st.caption('Historical M5 evaluation; these results do not measure the uploaded-data forecasting prototype.')
    path = DATA / 'member4_results.zip'
    if not path.exists():
        st.error('Upload member4_results.zip to the data folder in GitHub.')
        st.stop()
    with zipfile.ZipFile(path) as z:
        tables = {name: pd.read_csv(z.open(name + '.csv')) for name in ['overall','robustness','series_test','store_test','category_test','strategy_comparison']}
    overall = tables['overall'].query("period == 'test'").sort_values('WAPE_pct')
    st.subheader('Final model comparison')
    st.plotly_chart(px.bar(overall, x='model', y='WAPE_pct', title='Test WAPE (%)', text_auto='.2f'), use_container_width=True)
    st.dataframe(overall[['model','MAE','RMSE','WAPE_pct','Bias_pct']].round(2), hide_index=True)
    st.subheader('Historical model stability')
    robust = tables['robustness'].sort_values('mean')
    st.plotly_chart(px.bar(robust, x='model', y='mean', title='Mean historical-window WAPE (%)', text_auto='.2f'), use_container_width=True)
    st.caption('Historical windows may overlap; results are not independent tests.')
    st.subheader('Store and category performance')
    model = st.selectbox('Evaluation model', sorted(overall.model.unique()), index=sorted(overall.model.unique()).index('LightGBM'))
    for key, field in [('store_test','store_id'), ('category_test','cat_id')]:
        part = tables[key].query('model == @model').sort_values('WAPE_pct', ascending=False)
        st.plotly_chart(px.bar(part, x=field, y='WAPE_pct', color='Bias_pct', title=f'{model}: WAPE and bias by {field}', text_auto='.2f'), use_container_width=True)
    series = tables['series_test'].query('model == @model').sort_values('WAPE_pct', ascending=False)
    st.write('Highest relative forecast errors')
    st.dataframe(series[['store_id','cat_id','WAPE_pct','Bias_pct','absolute_error_units']].round(2), hide_index=True)
    st.caption('Positive bias indicates overforecasting; negative bias indicates underforecasting. Consider both relative and absolute errors when prioritizing inventory reviews.')
    st.subheader('Forecasting strategy comparison')
    strategy = tables['strategy_comparison']
    st.plotly_chart(px.bar(strategy, x='strategy', y='WAPE_pct', text_auto='.2f'), use_container_width=True)
    st.dataframe(strategy[['strategy','WAPE_pct','Bias_pct','MAE','RMSE']].round(2), hide_index=True)
    st.info('Use historical accuracy and bias to prioritize inventory review. These results do not quantify actual stockouts or inventory costs.')
else:
    try:
        from forecast_engine import forecast_next_28, validate_recent_28
    except ImportError as exc:
        st.error(f'Forecast engine import failed: {exc}. Confirm the updated forecast_engine.py is on the deployed branch, then reboot the app.')
        st.stop()
    st.subheader('Upload sales data → next 28-day forecast')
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
        st.plotly_chart(px.line(chosen,x='date',y='forecast_units',title=f'Next 28 days — {store} / {cat}'),use_container_width=True)
        st.download_button('Download all forecast predictions',result.to_csv(index=False),'next_28_day_forecast.csv','text/csv')
        st.caption('Actual future sales are not available at forecast time; WAPE can only be calculated after those sales occur.')

