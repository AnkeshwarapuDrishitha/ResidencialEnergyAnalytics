import streamlit as st
import matplotlib as plt
import seaborn as sns
import altair as alt
from forecast import loaddata,predict_usage,train_forecast_model     #importing data from one file to another file
st.set_page_config(page_title="Restential energy Analysis")
st.title("Resitance energy Analysis")
tab1,tab2=st.tabs(["dashboard","Bot Assistant"])
with tab1:
    st.title("Dashboard of analysis")
    uploaded_file=st.file_uploader("upload csv file")

    if uploaded_file:
        df=loaddata(uploaded_file)
        if not {'timestamp','usage_kwh'}.issubset(df.columns):
            st.error("csv numst contain timestamp,usage_kwh")
            st.stop()
            #chart 1:Line chart
        st.subheader("Usage over time")
        st.line_chart(df.set_index('timestamp')['usage_kwh'])

        #chart 2: Hourly usage bar+++
        st.subheader("Hourly usage")
        df_groupbyhour=df.groupby('hour')['usage_kwh'].sum().reset_index()
        bar_chart=alt.Chart(df_groupbyhour).mark_bar().encode(x='hour:O',y='usage_kwh:Q',tooltip=['hour','usage_kwh']).properties(height=300)    #customize our own  bar graph
        st.altair_chart(bar_chart,use_container_width=True)