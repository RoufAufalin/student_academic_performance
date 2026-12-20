
import streamlit as st
import pandas as pd
import joblib
import numpy as np


# Mapping fitur kategorikal

category_mapping = {
    'Marital_status': {
        1: 'Single',
        2: 'Married',
        3: 'Widower',
        4: 'Divorced',
        5: 'Facto union',
        6: 'Legally separated'
    },

    'Application_mode': {
        1: '1st phase - General contingent',
        2: 'Ordinance No. 612/93',
        5: '1st phase - Special contingent (Azores)',
        7: 'Holders of other higher courses',
        10: 'Ordinance No. 854-B/99',
        15: 'International student (bachelor)',
        16: '1st phase - Special contingent (Madeira)',
        17: '2nd phase - General contingent',
        18: '3rd phase - General contingent',
        26: 'Ordinance No. 533-A/99 (Different Plan)',
        27: 'Ordinance No. 533-A/99 (Other Institution)',
        39: 'Over 23 years old',
        42: 'Transfer',
        43: 'Change of course',
        44: 'Technological specialization diploma holders',
        51: 'Change of institution/course',
        53: 'Short cycle diploma holders',
        57: 'Change of institution/course (International)'
    },

    'Application_order': {
        i: f'{i} - ' + (
            'First choice' if i == 0 else
            'Last choice' if i == 9 else
            f'Choice {i + 1}'
        )
        for i in range(10)
    },

    'Course': {
        33: 'Biofuel Production Technologies',
        171: 'Animation and Multimedia Design',
        8014: 'Social Service (Evening)',
        9003: 'Agronomy',
        9070: 'Communication Design',
        9085: 'Veterinary Nursing',
        9119: 'Informatics Engineering',
        9130: 'Equinculture',
        9147: 'Management',
        9238: 'Social Service',
        9254: 'Tourism',
        9500: 'Nursing',
        9556: 'Oral Hygiene',
        9670: 'Advertising and Marketing Management',
        9773: 'Journalism and Communication',
        9853: 'Basic Education',
        9991: 'Management (Evening)'
    },

    'Daytime_evening_attendance': {
        1: 'Daytime',
        0: 'Evening'
    },

    'Previous_qualification': {
        1: 'Secondary education',
        2: "Higher education - Bachelor's degree",
        3: 'Higher education - Degree',
        4: "Higher education - Master's",
        5: 'Higher education - Doctorate',
        6: 'Frequency of higher education',
        9: '12th year - Not completed',
        10: '11th year - Not completed',
        12: 'Other - 11th year of schooling',
        14: '10th year of schooling',
        15: '10th year - Not completed',
        19: 'Basic education 3rd cycle',
        38: 'Basic education 2nd cycle',
        39: 'Technological specialization course',
        40: 'Higher education - Degree (1st cycle)',
        42: 'Professional higher technical course',
        43: "Higher education - Master's (2nd cycle)"
    },

    'Nacionality': {
        1: 'Portuguese',
        2: 'German',
        6: 'Spanish',
        11: 'Italian',
        13: 'Dutch',
        14: 'English',
        17: 'Lithuanian',
        21: 'Angolan',
        22: 'Cape Verdean',
        24: 'Guinean',
        25: 'Mozambican',
        26: 'Santomean',
        32: 'Turkish',
        41: 'Brazilian',
        62: 'Romanian',
        100: 'Moldovan',
        101: 'Mexican',
        103: 'Ukrainian',
        105: 'Russian',
        108: 'Cuban',
        109: 'Colombian'
    }
}


category_mapping.update({
    'Mothers_qualification': {
        1: 'Secondary Education - 12th Year',
        2: "Higher Education - Bachelor's Degree",
        3: 'Higher Education - Degree',
        4: "Higher Education - Master's",
        5: 'Higher Education - Doctorate',
        6: 'Frequency of Higher Education',
        9: '12th Year - Not Completed',
        10: '11th Year - Not Completed',
        11: '7th Year (Old)',
        12: 'Other - 11th Year',
        14: '10th Year of Schooling',
        18: 'General Commerce Course',
        19: 'Basic Education 3rd Cycle',
        22: 'Technical-professional Course',
        26: '7th Year of Schooling',
        27: '2nd Cycle of General High School',
        29: '9th Year - Not Completed',
        30: '8th Year of Schooling',
        34: 'Unknown',
        35: "Can't Read or Write",
        36: 'Can Read Without 4th Year',
        37: 'Basic Education 1st Cycle',
        38: 'Basic Education 2nd Cycle',
        39: 'Technological Specialization Course',
        40: 'Higher Education - Degree (1st Cycle)',
        41: 'Specialized Higher Studies Course',
        42: 'Professional Higher Technical Course',
        43: "Higher Education - Master's (2nd Cycle)",
        44: 'Higher Education - Doctorate (3rd Cycle)'
    },

    'Fathers_qualification': {
        1: 'Secondary Education - 12th Year',
        2: "Higher Education - Bachelor's Degree",
        3: 'Higher Education - Degree',
        4: "Higher Education - Master's",
        5: 'Higher Education - Doctorate',
        6: 'Frequency of Higher Education',
        9: '12th Year - Not Completed',
        10: '11th Year - Not Completed',
        11: '7th Year (Old)',
        12: 'Other - 11th Year',
        13: '2nd Year Complementary High School',
        14: '10th Year of Schooling',
        18: 'General Commerce Course',
        19: 'Basic Education 3rd Cycle',
        20: 'Complementary High School Course',
        22: 'Technical-professional Course',
        25: 'Complementary High School - Not Concluded',
        26: '7th Year of Schooling',
        27: '2nd Cycle of General High School',
        29: '9th Year - Not Completed',
        30: '8th Year of Schooling',
        31: 'General Course of Administration and Commerce',
        33: 'Supplementary Accounting and Administration',
        34: 'Unknown',
        35: "Can't Read or Write",
        36: 'Can Read Without 4th Year',
        37: 'Basic Education 1st Cycle',
        38: 'Basic Education 2nd Cycle',
        39: 'Technological Specialization Course',
        40: 'Higher Education - Degree (1st Cycle)',
        41: 'Specialized Higher Studies Course',
        42: 'Professional Higher Technical Course',
        43: "Higher Education - Master's (2nd Cycle)",
        44: 'Higher Education - Doctorate (3rd Cycle)'
    },

    'Mothers_occupation': {
        0: 'Student',
        1: 'Legislative and Executive Directors',
        2: 'Intellectual and Scientific Specialists',
        3: 'Intermediate Level Technicians',
        4: 'Administrative Staff',
        5: 'Personal Services and Sales Workers',
        6: 'Agriculture, Fisheries and Forestry Workers',
        7: 'Industry and Construction Workers',
        8: 'Machine Operators and Assemblers',
        9: 'Unskilled Workers',
        10: 'Armed Forces Professions',
        90: 'Other Situation',
        99: '(Blank)',
        122: 'Health Professionals',
        123: 'Teachers',
        125: 'ICT Specialists',
        131: 'Science and Engineering Technicians',
        132: 'Intermediate Health Technicians',
        134: 'Legal, Social, Sports and Cultural Technicians',
        141: 'Office Workers and Secretaries',
        143: 'Accounting and Financial Operators',
        144: 'Other Administrative Support Staff',
        151: 'Personal Service Workers',
        152: 'Sellers',
        153: 'Personal Care Workers',
        171: 'Skilled Construction Workers',
        173: 'Printing and Precision Instrument Workers',
        175: 'Food Processing and Other Industry Workers',
        191: 'Cleaning Workers',
        192: 'Unskilled Agricultural Workers',
        193: 'Unskilled Industry and Construction Workers',
        194: 'Meal Preparation Assistants'
    },

    'Fathers_occupation': {
        0: 'Student',
        1: 'Legislative and Executive Directors',
        2: 'Intellectual and Scientific Specialists',
        3: 'Intermediate Level Technicians',
        4: 'Administrative Staff',
        5: 'Personal Services and Sales Workers',
        6: 'Agriculture, Fisheries and Forestry Workers',
        7: 'Industry and Construction Workers',
        8: 'Machine Operators and Assemblers',
        9: 'Unskilled Workers',
        10: 'Armed Forces Professions',
        90: 'Other Situation',
        99: '(Blank)',
        101: 'Armed Forces Officers',
        102: 'Armed Forces Sergeants',
        103: 'Other Armed Forces Personnel',
        112: 'Administrative and Commercial Directors',
        114: 'Hotel and Service Directors',
        121: 'Physical Sciences and Engineering Specialists',
        122: 'Health Professionals',
        123: 'Teachers',
        124: 'Finance and Administration Specialists',
        131: 'Science and Engineering Technicians',
        132: 'Intermediate Health Technicians',
        134: 'Legal, Social, Sports and Cultural Technicians',
        135: 'ICT Technicians',
        141: 'Office Workers and Secretaries',
        143: 'Accounting and Financial Operators',
        144: 'Other Administrative Support Staff',
        151: 'Personal Service Workers',
        152: 'Sellers',
        153: 'Personal Care Workers',
        154: 'Protection and Security Personnel',
        161: 'Market-oriented Farmers',
        163: 'Subsistence Farmers and Fishermen',
        171: 'Skilled Construction Workers',
        172: 'Metalworking Workers',
        174: 'Electrical and Electronics Workers',
        175: 'Food Processing and Other Industry Workers',
        181: 'Fixed Plant and Machine Operators',
        182: 'Assembly Workers',
        183: 'Vehicle Drivers',
        192: 'Unskilled Agricultural Workers',
        193: 'Unskilled Industry and Construction Workers',
        194: 'Meal Preparation Assistants',
        195: 'Street Vendors and Street Service Providers'
    }
})


# Mapping fitur biner
binary_mapping = {
    'Displaced': {0: 'No', 1: 'Yes'},
    'Educational_special_needs': {0: 'No', 1: 'Yes'},
    'Debtor': {0: 'No', 1: 'Yes'},
    'Tuition_fees_up_to_date': {0: 'No', 1: 'Yes'},
    'Gender': {0: 'Female', 1: 'Male'},
    'Scholarship_holder': {0: 'No', 1: 'Yes'},
    'International': {0: 'No', 1: 'Yes'}
}


# Konfigurasi halaman
st.set_page_config(
    page_title="Student Dropout Prediction",
    page_icon="🎓",
    layout="wide"
)

# Load model
@st.cache_resource
def load_model():
    return joblib.load("model/random_forest_model.joblib")

model = load_model()

# Ambil informasi preprocessing
preprocessor = model.named_steps["preprocessor"]

categorical_features = next(
    columns for name, transformer, columns
    in preprocessor.transformers_
    if name == "categorical"
)

numerical_features = next(
    columns for name, transformer, columns
    in preprocessor.transformers_
    if name == "numerical"
)

encoder = preprocessor.named_transformers_["categorical"]
scaler = preprocessor.named_transformers_["numerical"]

# Default nilai numerik menggunakan mean data training
numerical_defaults = dict(
    zip(numerical_features, scaler.mean_)
)

# Judul aplikasi
st.title("🎓 Student Dropout Prediction")
st.write(
    "Aplikasi prediksi status mahasiswa menggunakan "
    "model Machine Learning Random Forest."
)

st.divider()

st.subheader("Student Information")
st.write("Masukkan karakteristik mahasiswa pada form berikut.")

input_data = {}

with st.form("prediction_form"):

    st.markdown("#### Categorical Features")

    categorical_columns = st.columns(2)

    for i, feature in enumerate(categorical_features):
        options = [
            value.item() if isinstance(value, np.generic) else value
            for value in encoder.categories_[i]
        ]

        with categorical_columns[i % 2]:
            mapping = category_mapping.get(
                feature,
                binary_mapping.get(feature, {})
            )

            input_data[feature] = st.selectbox(
                feature.replace("_", " "),
                options=options,
                format_func=lambda value: mapping.get(
                    int(value),
                    f"Other category (Code {value})"
                )
            )
        

    st.divider()
    st.markdown("#### Numerical Features")

    numerical_columns = st.columns(2)

    for i, feature in enumerate(numerical_features):
        with numerical_columns[i % 2]:
            input_data[feature] = st.number_input(
                feature.replace("_", " "),
                value=float(numerical_defaults[feature]),
                step=1.0,
                format="%.3f"
            )

    submitted = st.form_submit_button(
        "Predict Student Status",
        use_container_width=True
    )

# Prediksi
if submitted:
    feature_order = list(preprocessor.feature_names_in_)

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_order
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]
    classes = model.named_steps["classifier"].classes_

    probability_dict = dict(zip(classes, probabilities))

    st.divider()
    st.subheader("Prediction Result")

    if prediction == "Dropout":
        st.error("Prediction: Dropout")
    else:
        st.success("Prediction: Not Dropout")

    st.metric(
        "Dropout Model Score",
        f"{probability_dict['Dropout'] * 100:.2f}%"
    )

    st.caption(
        "Model score merupakan estimasi probabilitas dari model, "
        "bukan probabilitas risiko yang sudah dikalibrasi."
    )
