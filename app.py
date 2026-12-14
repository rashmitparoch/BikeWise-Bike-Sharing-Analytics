
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import os

# =====================================================
# STAGE 9: BIKEWISE DASHBOARD
# =====================================================

st.set_page_config(
    page_title="BikeWise | Demand Analytics",
    page_icon="🚲",
    layout="wide"
)

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("data/bikes_clean.csv")

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load(
        "notebooks/models/bike_model.joblib"
    )

try:
    bikes = load_data()
    model_package = load_model()
    model = model_package["model"]

except Exception as e:
    st.error(f"Unable to load project files: {e}")
    st.stop()

# =====================================================
# HEADER
# =====================================================

st.title("🚲 BikeWise")
st.subheader("Bike Sharing Demand Analytics & Forecasting")

st.markdown(
    "An interactive platform for exploring bike rental "
    "patterns and predicting hourly demand."
)

st.divider()

# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Dashboard Page",
    [
        "Overview",
        "Demand Analysis",
        "Weather Insights",
        "Demand Prediction",
        "Model Performance"
    ]
)

# =====================================================
# OVERVIEW PAGE
# =====================================================

if page == "Overview":

    st.header("Project Overview")

    total_rentals = int(bikes["cnt"].sum())
    average_rentals = round(bikes["cnt"].mean(), 2)
    peak_rentals = int(bikes["cnt"].max())

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Rentals", f"{total_rentals:,}")
    col2.metric("Average Hourly Rentals", average_rentals)
    col3.metric("Peak Hourly Rentals", peak_rentals)

    st.subheader("Hourly Rental Distribution")

    hourly_data = bikes.groupby("hr")["cnt"].mean().reset_index()

    fig = px.line(
        hourly_data,
        x="hr",
        y="cnt",
        markers=True,
        title="Average Bike Rentals by Hour"
    )

    fig.update_layout(
        xaxis_title="Hour of the Day",
        yaxis_title="Average Rentals"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Dataset Preview")
    st.dataframe(bikes.head(10), use_container_width=True)


elif page == "Demand Analysis":

    st.header("📊 Bike Rental Demand Analysis")

    st.markdown(
        "Explore how bike rental demand changes "
        "throughout the day, week and year."
    )

    st.divider()

    # -----------------------------------------
    # 1. HOURLY DEMAND
    # -----------------------------------------

    st.subheader("Hourly Rental Patterns")

    hourly_data = (
        bikes.groupby("hr")["cnt"]
        .mean()
        .reset_index()
    )

    fig_hour = px.bar(
        hourly_data,
        x="hr",
        y="cnt",
        color="cnt",
        color_continuous_scale="Viridis",
        title="Average Bike Rentals by Hour"
    )

    fig_hour.update_layout(
        xaxis_title="Hour of Day",
        yaxis_title="Average Rentals",
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig_hour,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------
    # 2. WEEKDAY DEMAND
    # -----------------------------------------

    st.subheader("Demand by Day of the Week")

    weekday_names = {
        0: "Sunday",
        1: "Monday",
        2: "Tuesday",
        3: "Wednesday",
        4: "Thursday",
        5: "Friday",
        6: "Saturday"
    }

    weekday_data = (
        bikes.groupby("weekday")["cnt"]
        .mean()
        .reset_index()
    )

    weekday_data["Day"] = (
        weekday_data["weekday"].map(weekday_names)
    )

    fig_weekday = px.bar(
        weekday_data,
        x="Day",
        y="cnt",
        color="cnt",
        color_continuous_scale="Blues",
        title="Average Bike Rentals by Weekday"
    )

    fig_weekday.update_layout(
        xaxis_title="Day",
        yaxis_title="Average Rentals",
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig_weekday,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------
    # 3. MONTHLY DEMAND
    # -----------------------------------------

    st.subheader("Monthly Rental Trends")

    month_names = {
        1: "January",
        2: "February",
        3: "March",
        4: "April",
        5: "May",
        6: "June",
        7: "July",
        8: "August",
        9: "September",
        10: "October",
        11: "November",
        12: "December"
    }

    monthly_data = (
        bikes.groupby("mnth")["cnt"]
        .mean()
        .reset_index()
    )

    monthly_data["Month"] = (
        monthly_data["mnth"].map(month_names)
    )

    fig_month = px.line(
        monthly_data,
        x="Month",
        y="cnt",
        markers=True,
        title="Average Bike Rentals by Month"
    )

    fig_month.update_layout(
        xaxis_title="Month",
        yaxis_title="Average Rentals"
    )

    st.plotly_chart(
        fig_month,
        use_container_width=True
    )



elif page == "Weather Insights":

    st.header("🌦️ Weather Impact Analysis")

    st.markdown(
        "Explore how weather conditions and temperature "
        "influence bike rental demand."
    )

    st.divider()

    # -----------------------------------------
    # 1. WEATHER CONDITION ANALYSIS
    # -----------------------------------------

    st.subheader("Bike Rentals by Weather Condition")

    weather_names = {
        1: "Clear / Few Clouds",
        2: "Mist / Cloudy",
        3: "Light Rain / Snow",
        4: "Heavy Rain / Snow"
    }

    weather_data = (
        bikes.groupby("weathersit")["cnt"]
        .mean()
        .reset_index()
    )

    weather_data["Weather"] = (
        weather_data["weathersit"].map(weather_names)
    )

    fig_weather = px.bar(
        weather_data,
        x="Weather",
        y="cnt",
        color="cnt",
        color_continuous_scale="Blues",
        title="Average Rentals Across Weather Conditions"
    )

    fig_weather.update_layout(
        xaxis_title="Weather Condition",
        yaxis_title="Average Rentals",
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig_weather,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------
    # 2. TEMPERATURE VS DEMAND
    # -----------------------------------------

    st.subheader("Temperature vs Rental Demand")

    temp_data = bikes.copy()

    temp_data["Temperature_C"] = (
        temp_data["temp"] * 47 - 8
    )

    fig_temp = px.scatter(
        temp_data,
        x="Temperature_C",
        y="cnt",
        opacity=0.35,
        trendline="ols",
        title="Relationship Between Temperature and Rentals",
        labels={
            "Temperature_C": "Temperature (°C)",
            "cnt": "Bike Rentals"
        }
    )

    st.plotly_chart(
        fig_temp,
        use_container_width=True
    )

    st.divider()

    # -----------------------------------------
    # 3. HUMIDITY VS DEMAND
    # -----------------------------------------

    st.subheader("Humidity vs Rental Demand")

    humidity_data = bikes.copy()

    humidity_data["Humidity_Percent"] = (
        humidity_data["hum"] * 100
    )

    fig_humidity = px.scatter(
        humidity_data,
        x="Humidity_Percent",
        y="cnt",
        opacity=0.35,
        title="Relationship Between Humidity and Rentals",
        labels={
            "Humidity_Percent": "Humidity (%)",
            "cnt": "Bike Rentals"
        }
    )

    st.plotly_chart(
        fig_humidity,
        use_container_width=True
    )


elif page == "Demand Prediction":

    st.title("Demand Prediction")
    st.write(
        "Estimate hourly bike rental demand using selected "
        "weather and calendar conditions."
    )

    st.info(
        "This is a scenario-based prediction, not a live forecast. "
        "The result depends on the conditions you enter."
    )

    # Calendar inputs
    st.subheader("1. Calendar Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        hour = st.selectbox(
            "Hour of the day",
            list(range(24)),
            index=17
        )

    with col2:
        weekday = st.selectbox(
            "Day of the week",
            options=list(range(7)),
            format_func=lambda x: [
                "Sunday", "Monday", "Tuesday",
                "Wednesday", "Thursday", "Friday", "Saturday"
            ][x]
        )

    with col3:
        month = st.selectbox(
            "Month",
            options=list(range(1, 13)),
            format_func=lambda x: [
                "January", "February", "March", "April",
                "May", "June", "July", "August",
                "September", "October", "November", "December"
            ][x - 1]
        )

    col4, col5 = st.columns(2)

    with col4:
        holiday = st.selectbox(
            "Is it a holiday?",
            ["No", "Yes"]
        )

    with col5:
        workingday = st.selectbox(
            "Is it a working day?",
            ["Yes", "No"]
        )

    # Weather inputs
    st.subheader("2. Weather Conditions")

    col6, col7, col8 = st.columns(3)

    with col6:
        temperature = st.slider(
            "Temperature (°C)",
            min_value=-8.0,
            max_value=39.0,
            value=20.0
        )

    with col7:
        humidity = st.slider(
            "Humidity (%)",
            min_value=0,
            max_value=100,
            value=60
        )

    with col8:
        windspeed = st.slider(
            "Wind Speed (km/h)",
            min_value=0.0,
            max_value=67.0,
            value=10.0
        )

    season = st.selectbox(
        "Season",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "Spring",
            2: "Summer",
            3: "Autumn",
            4: "Winter"
        }[x]
    )

    weather = st.selectbox(
        "Weather Situation",
        options=[1, 2, 3, 4],
        format_func=lambda x: {
            1: "Clear / Few Clouds",
            2: "Mist / Cloudy",
            3: "Light Rain / Snow",
            4: "Heavy Rain / Snow"
        }[x]
    )

    st.caption(
        "Choose holiday and working-day status consistently "
        "with the selected date."
    )

    # Prediction
    if st.button("Predict Bike Rentals", type="primary"):

        # Create an input row with the exact model feature columns
        input_df = pd.DataFrame(
            0.0,
            index=[0],
            columns=model_package["feature_columns"],
            dtype=float
        )
        # Convert user-friendly values to the dataset's scale
        input_df.loc[0, "temp"] = (temperature + 8) / 47
        input_df.loc[0, "hum"] = humidity / 100
        input_df.loc[0, "windspeed"] = windspeed / 67

        input_df.loc[0, "holiday"] = 1 if holiday == "Yes" else 0
        input_df.loc[0, "workingday"] = (
            1 if workingday == "Yes" else 0
        )

        # Cyclic time features
        input_df.loc[0, "hour_sin"] = np.sin(
            2 * np.pi * hour / 24
        )
        input_df.loc[0, "hour_cos"] = np.cos(
            2 * np.pi * hour / 24
        )

        input_df.loc[0, "weekday_sin"] = np.sin(
            2 * np.pi * weekday / 7
        )
        input_df.loc[0, "weekday_cos"] = np.cos(
            2 * np.pi * weekday / 7
        )

        input_df.loc[0, "month_sin"] = np.sin(
            2 * np.pi * month / 12
        )
        input_df.loc[0, "month_cos"] = np.cos(
            2 * np.pi * month / 12
        )

        # One-hot encoded season and weather features
        season_column = f"season_{season}"
        weather_column = f"weathersit_{weather}"

        if season_column in input_df.columns:
            input_df.loc[0, season_column] = 1

        if weather_column in input_df.columns:
            input_df.loc[0, weather_column] = 1

        # Keep the exact feature order used during training
        input_df = input_df[model_package["feature_columns"]]

        prediction = model.predict(input_df)[0]
        prediction = max(0, int(round(prediction)))

        st.divider()

        st.subheader("Prediction Result")

        st.metric(
            label="Estimated Bike Rentals",
            value=f"{prediction:,}",
            help="Estimated number of rentals in one hour."
        )

        st.success(
            f"The model estimates approximately "
            f"{prediction:,} bike rentals for the selected conditions."
        )

        st.caption(
            "This is a machine-learning estimate. Actual demand "
            "may differ, particularly during unusually busy periods."
        )


elif page == "Model Performance":

    st.title("Model Performance")
    st.write(
        "Evaluate the performance of machine learning models "
        "and understand the factors influencing rental demand."
    )

    st.subheader("1. Best Model Performance")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("MAE", "85.49")

    with col2:
        st.metric("RMSE", "122.36")

    with col3:
        st.metric("R² Score", "0.68")

    st.caption(
        "These metrics were calculated on the held-out test dataset "
        "(September–December 2012)."
    )

    st.divider()

    st.subheader("2. Model Comparison")

    comparison_df = pd.DataFrame({
        "Model": [
            "Baseline Model",
            "Linear Regression",
            "Random Forest"
        ],
        "MAE": [170.51, 113.42, 85.49],
        "RMSE": [226.03, 181.10, 122.36],
        "R² Score": [-0.08, 0.31, 0.68]
    })

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        comparison_df,
        x="Model",
        y="MAE",
        color="Model",
        title="Comparison of Models – Mean Absolute Error",
        text="MAE"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Random Forest achieved the lowest MAE and RMSE "
        "and the highest R² score among the three models."
    )

    st.divider()

    st.subheader("3. Feature Importance")

    feature_importance = pd.DataFrame({
        "Feature": model_package["feature_columns"],
        "Importance": model.feature_importances_
    })

    feature_importance = feature_importance.sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    fig2 = px.bar(
        feature_importance.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 10 Features Influencing Predictions"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    st.subheader("4. Key Model Insights")

    st.markdown("""
    - **Time of day:** Hour-based cyclic features are the strongest
      predictors of rental demand.
    - **Temperature:** Higher temperatures generally correspond
      to higher rental demand in this dataset.
    - **Working day:** Workday conditions also contribute to
      predicting rental patterns.
    - **Random Forest:** It performed better than the baseline
      and Linear Regression models on the test dataset.
    """)

    st.warning(
        "Model limitation: The Random Forest tends to underestimate "
        "demand during high-demand periods. Predictions should therefore "
        "be treated as estimates, not exact rental counts."
    )


    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", model_package["test_mae"])
    col2.metric("RMSE", model_package["test_rmse"])
    col3.metric("R² Score", model_package["test_r2"])
