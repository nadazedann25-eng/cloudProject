import streamlit as st
import pandas as pd
import time

from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.clustering import KMeans
from pyspark.ml.regression import LinearRegression
from pyspark.ml.classification import LogisticRegression, DecisionTreeClassifier, RandomForestClassifier
from pyspark.sql.functions import when, col
from pyspark.sql.types import FloatType
from pyspark.sql.functions import udf

# ============================
# Spark Initialization
# ============================
spark = SparkSession.builder \
    .appName("CloudDistributedAnalytics") \
    .getOrCreate()

# ============================
# Sidebar - Control Panel
# ============================
st.sidebar.title("🛠 لوحة التحكم")

selected_task = st.sidebar.selectbox(
    "اختر نوع المعالجة",
    [
        "تحليل وصفي",
        "تجميع KMeans",
        "انحدار خطي",
        "انحدار لوجستي",
        "تصنيف Decision Tree",
        "تصنيف Random Forest"
    ]
)

cluster_count = st.sidebar.slider("عدد العناقيد", 2, 10, 3)
run_process = st.sidebar.button("ابدأ المعالجة")

# ============================
# Main Page
# ============================
st.title("☁️ نظام تحليل بيانات موزّع")
st.markdown("### تطبيق سحابي لتحليل البيانات باستخدام PySpark")

# ============================
# File Upload
# ============================
st.header("📂 تحميل البيانات")
uploaded_data = st.file_uploader(
    "ارفع ملف بيانات (CSV / JSON / TXT / PDF)",
    type=["csv", "json", "txt", "pdf"]
)

if uploaded_data and run_process:
    file_ext = uploaded_data.name.split('.')[-1].lower()

    try:
        if file_ext == "csv":
            df = pd.read_csv(uploaded_data)
        elif file_ext == "json":
            df = pd.read_json(uploaded_data)
        elif file_ext == "txt":
            df = pd.read_csv(uploaded_data, sep="\t")
        elif file_ext == "pdf":
            from PyPDF2 import PdfReader
            reader = PdfReader(uploaded_data)
            text = []
            for p in reader.pages:
                text.append(p.extract_text())
            df = pd.DataFrame({"Text": "\n".join(text).splitlines()})
        else:
            st.error("صيغة الملف غير مدعومة")
            st.stop()
    except Exception as err:
        st.error(f"خطأ في قراءة الملف: {err}")
        st.stop()

    st.success("✅ تم تحميل الملف بنجاح")
    st.write(f"عدد السجلات: {df.shape[0]} | عدد الأعمدة: {df.shape[1]}")

    # ============================
    # Tabs Layout
    # ============================
    tab_data, tab_analysis, tab_perf = st.tabs(
        ["📊 البيانات", "🤖 التحليل", "⚡ الأداء"]
    )

    numeric_features = df.select_dtypes(include=["int", "float"]).columns.tolist()

    with tab_data:
        st.subheader("معاينة البيانات")
        st.dataframe(df.head())
        st.subheader("القيم المفقودة")
        st.write(df.isnull().sum())

    if numeric_features:
        spark_df = spark.createDataFrame(df)
        assembler = VectorAssembler(
            inputCols=numeric_features[:-1],
            outputCol="features"
        )
        prepared_data = assembler.transform(spark_df)

        start = time.time()

        with tab_analysis:
            if selected_task == "تحليل وصفي":
                st.subheader("📊 الإحصاءات الوصفية")
                st.write(df.describe())

            elif selected_task == "تجميع KMeans":
                model = KMeans(k=cluster_count, seed=42).fit(prepared_data)
                result = model.transform(prepared_data)
                st.write(result.select(numeric_features + ["prediction"]).limit(10).toPandas())

            elif selected_task == "انحدار خطي":
                lr = LinearRegression(
                    featuresCol="features",
                    labelCol=numeric_features[-1]
                )
                model = lr.fit(prepared_data)
                coef_df = pd.DataFrame({
                    "Feature": numeric_features[:-1],
                    "Weight": model.coefficients
                })
                st.dataframe(coef_df)
                st.write("Bias:", model.intercept)

            elif selected_task == "انحدار لوجستي":
                label_col = numeric_features[-1]
                avg = spark_df.select(label_col).groupBy().mean().collect()[0][0]
                labeled = spark_df.withColumn(
                    "label",
                    when(col(label_col) > avg, 1).otherwise(0)
                )
                data_lr = assembler.transform(labeled)
                model = LogisticRegression(
                    featuresCol="features",
                    labelCol="label"
                ).fit(data_lr)
                pred = model.transform(data_lr)
                prob_udf = udf(lambda v: float(v[1]), FloatType())
                pred = pred.withColumn("probability_1", prob_udf(col("probability")))
                st.write(pred.select("label", "prediction", "probability_1").limit(10).toPandas())

            elif selected_task == "تصنيف Decision Tree":
                label_col = numeric_features[-1]
                avg = spark_df.select(label_col).groupBy().mean().collect()[0][0]
                labeled = spark_df.withColumn(
                    "label",
                    when(col(label_col) > avg, 1).otherwise(0)
                )
                data_dt = assembler.transform(labeled)
                model = DecisionTreeClassifier(
                    featuresCol="features",
                    labelCol="label"
                ).fit(data_dt)
                st.write(model.transform(data_dt).select("label", "prediction").limit(10).toPandas())

            elif selected_task == "تصنيف Random Forest":
                label_col = numeric_features[-1]
                avg = spark_df.select(label_col).groupBy().mean().collect()[0][0]
                labeled = spark_df.withColumn(
                    "label",
                    when(col(label_col) > avg, 1).otherwise(0)
                )
                data_rf = assembler.transform(labeled)
                model = RandomForestClassifier(
                    featuresCol="features",
                    labelCol="label",
                    numTrees=15
                ).fit(data_rf)
                st.write(model.transform(data_rf).select("label", "prediction").limit(10).toPandas())

        end = time.time()

        with tab_perf:
            exec_time = end - start
            st.metric("⏱ زمن التنفيذ (ثانية)", f"{exec_time:.2f}")

else:
    st.info("⬆️ يرجى رفع ملف بيانات ثم اختيار نوع المعالجة")

