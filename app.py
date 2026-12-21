
import streamlit as st
import pandas as pd
import joblib


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================

st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)


# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("model/logistic_regression_model.joblib")


model = load_model()

preprocessor = model.named_steps["preprocessor"]


# ==========================================
# DAFTAR FITUR
# ==========================================

nominal_features = [
    "Marital_status",
    "Course",
    "Application_mode",
    "Previous_qualification"
]

binary_features = [
    "Gender",
    "Daytime_evening_attendance",
    "Debtor",
    "Tuition_fees_up_to_date",
    "Scholarship_holder"
]

numerical_features = [
    "Age_at_enrollment",
    "Previous_qualification_grade",
    "Admission_grade",
    "Curricular_units_1st_sem_credited",
    "Curricular_units_1st_sem_enrolled",
    "Curricular_units_1st_sem_evaluations",
    "Curricular_units_1st_sem_approved",
    "Curricular_units_1st_sem_grade",
    "Curricular_units_1st_sem_without_evaluations",
    "Curricular_units_2nd_sem_credited",
    "Curricular_units_2nd_sem_enrolled",
    "Curricular_units_2nd_sem_evaluations",
    "Curricular_units_2nd_sem_approved",
    "Curricular_units_2nd_sem_grade",
    "Curricular_units_2nd_sem_without_evaluations"
]


# ==========================================
# MAPPING FITUR KATEGORIKAL
# ==========================================

category_mapping = {
    "Marital_status": {
        1: "Single",
        2: "Married",
        3: "Widower",
        4: "Divorced",
        5: "Facto union",
        6: "Legally separated"
    },

    "Course": {
        33: "Biofuel Production Technologies",
        171: "Animation and Multimedia Design",
        8014: "Social Service (Evening)",
        9003: "Agronomy",
        9070: "Communication Design",
        9085: "Veterinary Nursing",
        9119: "Informatics Engineering",
        9130: "Equinculture",
        9147: "Management",
        9238: "Social Service",
        9254: "Tourism",
        9500: "Nursing",
        9556: "Oral Hygiene",
        9670: "Advertising and Marketing Management",
        9773: "Journalism and Communication",
        9853: "Basic Education",
        9991: "Management (Evening)"
    },

    "Application_mode": {
        1: "1st phase - General contingent",
        2: "Ordinance No. 612/93",
        5: "1st phase - Special contingent (Azores)",
        7: "Holders of other higher courses",
        10: "Ordinance No. 854-B/99",
        15: "International student (bachelor)",
        16: "1st phase - Special contingent (Madeira)",
        17: "2nd phase - General contingent",
        18: "3rd phase - General contingent",
        26: "Ordinance No. 533-A/99 (Different Plan)",
        27: "Ordinance No. 533-A/99 (Other Institution)",
        39: "Over 23 years old",
        42: "Transfer",
        43: "Change of course",
        44: "Technological specialization diploma holders",
        51: "Change of institution/course",
        53: "Short cycle diploma holders",
        57: "Change of institution/course (International)"
    },

    "Previous_qualification": {
        1: "Secondary education",
        2: "Higher education - Bachelor's degree",
        3: "Higher education - Degree",
        4: "Higher education - Master's",
        5: "Higher education - Doctorate",
        6: "Frequency of higher education",
        9: "12th year - Not completed",
        10: "11th year - Not completed",
        12: "Other - 11th year of schooling",
        14: "10th year of schooling",
        15: "10th year - Not completed",
        19: "Basic education 3rd cycle",
        38: "Basic education 2nd cycle",
        39: "Technological specialization course",
        40: "Higher education - Degree (1st cycle)",
        42: "Professional higher technical course",
        43: "Higher education - Master's (2nd cycle)"
    }
}


# Mapping fitur biner
binary_mapping = {
    "Gender": {
        0: "Female",
        1: "Male"
    },
    "Daytime_evening_attendance": {
        0: "Evening",
        1: "Daytime"
    },
    "Debtor": {
        0: "No",
        1: "Yes"
    },
    "Tuition_fees_up_to_date": {
        0: "No",
        1: "Yes"
    },
    "Scholarship_holder": {
        0: "No",
        1: "Yes"
    }
}


# ==========================================
# AMBIL INFORMASI PREPROCESSING
# ==========================================

nominal_encoder = preprocessor.named_transformers_["nominal"]
numerical_scaler = preprocessor.named_transformers_["numerical"]

# Default numerik dari mean data training
numerical_defaults = dict(
    zip(numerical_features, numerical_scaler.mean_)
)


# ==========================================
# JUDUL APLIKASI
# ==========================================

st.title("🎓 Student Dropout Prediction")

st.write(
    "Aplikasi prediksi status mahasiswa menggunakan "
    "Machine Learning Logistic Regression."
)

st.info(
    "Masukkan informasi mahasiswa untuk memperoleh "
    "hasil prediksi status Dropout atau Graduate."
)

st.divider()


# ==========================================
# FORM INPUT
# ==========================================

st.subheader("Student Information")

input_data = {}

with st.form("prediction_form"):

    # --------------------------------------
    # FITUR KATEGORIKAL NOMINAL
    # --------------------------------------

    st.markdown("### Categorical Features")

    nominal_columns = st.columns(2)

    for i, feature in enumerate(nominal_features):

        encoder_index = nominal_features.index(feature)

        options = [
            value.item() if hasattr(value, "item") else value
            for value in nominal_encoder.categories_[encoder_index]
        ]

        mapping = category_mapping.get(feature, {})

        with nominal_columns[i % 2]:
            input_data[feature] = st.selectbox(
                feature.replace("_", " "),
                options=options,
                format_func=lambda value, mapping=mapping: mapping.get(
                    int(value),
                    f"Other category (Code {value})"
                )
            )

    st.divider()

    # --------------------------------------
    # FITUR BINER
    # --------------------------------------

    st.markdown("### Binary Features")

    binary_columns = st.columns(2)

    for i, feature in enumerate(binary_features):

        options = list(binary_mapping[feature].keys())

        with binary_columns[i % 2]:
            input_data[feature] = st.selectbox(
                feature.replace("_", " "),
                options=options,
                format_func=lambda value, mapping=binary_mapping[feature]: (
                    mapping[value]
                )
            )

    st.divider()

    # --------------------------------------
    # FITUR NUMERIK
    # --------------------------------------

    st.markdown("### Numerical Features")

    numerical_columns = st.columns(2)

    for i, feature in enumerate(numerical_features):

        with numerical_columns[i % 2]:

            # Nilai awal menggunakan mean data training
            default_value = float(numerical_defaults[feature])

            input_data[feature] = st.number_input(
                feature.replace("_", " "),
                value=default_value,
                min_value=0.0,
                step=1.0,
                format="%.2f"
            )

    st.divider()

    submitted = st.form_submit_button(
        "Predict Student Status",
        use_container_width=True
    )


# ==========================================
# PREDIKSI
# ==========================================

if submitted:

    feature_order = list(preprocessor.feature_names_in_)

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_order
    )

    # Prediksi kelas
    prediction = model.predict(input_df)[0]

    # Probabilitas masing-masing kelas
    probabilities = model.predict_proba(input_df)[0]

    classes = model.named_steps["classifier"].classes_

    probability_dict = dict(zip(classes, probabilities))

    dropout_probability = probability_dict[1]
    graduate_probability = probability_dict[0]

    st.divider()

    st.subheader("Prediction Result")

    if prediction == 1:

        st.error("Prediction: Dropout")

    else:

        st.success("Prediction: Graduate")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Dropout Score",
            f"{dropout_probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Graduate Score",
            f"{graduate_probability * 100:.2f}%"
        )

    st.caption(
        "Score merupakan estimasi probabilitas keluaran model "
        "dan belum tentu mencerminkan probabilitas risiko "
        "yang telah dikalibrasi."
    )
