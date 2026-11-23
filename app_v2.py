import io
import zipfile
import pandas as pd
import streamlit as st
import plotly.express as px
from forecast_engine import forecast_next_28, validate_recent_28

st.set_page_config(page_title='Walmart Sales Forecasting', page_icon='📈', layout='wide')
st.title('Walmart Sales Forecasting & Decision Support')
st.caption('Historical M5 evaluation + reusable 28-day forecasting prototype')

@st.cache_data
def read_step2():
    with zipfile.ZipFile('data/walmart_member2_results.zip') as z:
        pred = pd.read_csv(z.open('05_Forecasts/member2_predictions.csv'), parse_dates=['date'])
        scores = pd.read_csv(z.open('05_Forecasts/member2_preliminary_scores.csv'))
    return pred, scores

@st.cache_data
def read_step3():
    with zipfile.ZipFile('data/walmart_member3_integrated_results.zip') as z:
        ablation = pd.read_csv(z.open('member3_ablation_scores.csv'))
        backtest = pd.read_csv(z.open('member3_robustness_summary.csv'))
    return ablation, backtest

page = st.sidebar.radio('Explore', ['Model comparison', 'Historical forecast explorer', 'Pricing & calendar analysis', 'Upload & forecast'])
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
else:
    st.subheader('Upload sales data → next 28-day forecast')
    st.write('Upload a CSV containing **date, store_id, cat_id, units_sold**, with at least **528 consecutive daily observations per series** to enable validation and forecasting, and a common last date.')
    st.warning('This prototype retrains a **Sales Only** LightGBM. The validation metrics are from the uploaded data, not a guarantee of future accuracy.')
    template = pd.DataFrame({'date':['2025-01-01','2025-01-02'],'store_id':['CA_1','CA_1'],'cat_id':['FOODS','FOODS'],'units_sold':[1200,1250]})
    st.download_button('Download CSV format example (not enough rows to train)',template.to_csv(index=False),'sales_format_example.csv','text/csv')
    uploaded = st.file_uploader('Upload sales history',type=['csv'])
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
