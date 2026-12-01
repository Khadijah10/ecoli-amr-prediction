import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title='E. coli AMR Phenotype Predictor', page_icon='🧬', layout='centered')

st.title('🧬 E. coli Antimicrobial Resistance (AMR) Predictor')
st.markdown('Interactive clinical & veterinary antimicrobial stewardship screening tool trained on **laboratory-verified BV-BRC *Escherichia coli* surveillance data** (leak-free pipeline).')

@st.cache_resource
def load_model():
    return joblib.load('amr_model.joblib')

def map_antibiotic_class(abx: str) -> str:
    abx = str(abx).lower()
    if any(k in abx for k in ['ciprofloxacin', 'enrofloxacin', 'levofloxacin', 'moxifloxacin', 'nalidixic']):
        return 'Fluoroquinolone'
    if any(k in abx for k in ['ampicillin', 'amoxicillin', 'penicillin', 'piperacillin', 'ceftriaxone', 'cefotaxime', 'ceftazidime', 'cefepime', 'ceftiofur', 'cefuroxime', 'meropenem', 'imipenem', 'ertapenem', 'aztreonam']):
        return 'Beta-Lactam'
    if any(k in abx for k in ['gentamicin', 'amikacin', 'streptomycin', 'tobramycin', 'kanamycin']):
        return 'Aminoglycoside'
    if any(k in abx for k in ['tetracycline', 'doxycycline', 'minocycline', 'oxytetracycline']):
        return 'Tetracycline'
    if any(k in abx for k in ['trimethoprim', 'sulfamethoxazole', 'sulfisoxazole']):
        return 'Sulfonamide/Trimethoprim'
    if any(k in abx for k in ['colistin', 'polymyxin']):
        return 'Polymyxin'
    if any(k in abx for k in ['chloramphenicol', 'florfenicol']):
        return 'Phenicol'
    if any(k in abx for k in ['azithromycin', 'erythromycin']):
        return 'Macrolide'
    return 'Other'

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f'Could not load amr_model.joblib. Ensure it is uploaded to the repository root. Error: {e}')

st.sidebar.header('Isolate & Testing Parameters')
antibiotic = st.sidebar.selectbox('Target Antibiotic', ['ampicillin', 'amoxicillin/clavulanic acid', 'ceftriaxone', 'cefuroxime', 'piperacillin/tazobactam', 'meropenem', 'ertapenem', 'ciprofloxacin', 'enrofloxacin', 'gentamicin', 'tetracycline', 'trimethoprim/sulfamethoxazole', 'colistin'])
pathotype = st.sidebar.selectbox('E. coli Pathotype', ['General_Ecoli', 'UPEC', 'STEC/O157', 'APEC', 'ETEC'])
typing_method = st.sidebar.selectbox('Laboratory Typing Method', ['Broth dilution', 'Disk diffusion', 'MIC', 'Agar dilution', 'Unknown'])
testing_standard = st.sidebar.selectbox('Testing Standard', ['CLSI', 'EUCAST', 'Unknown'])
testing_year = st.sidebar.slider('Testing Standard Year', 2010, 2025, 2020)

has_companion = st.sidebar.checkbox('Companion Antibiogram Panel Available?', value=True)
if has_companion:
    num_abx = st.sidebar.slider('Total Antibiotics Tested on Isolate', 2, 20, 6)
    co_res_pct = st.sidebar.slider('Resistance Rate Across Other Tested Drugs (%)', 0, 100, 33)
    other_abx_res_rate = co_res_pct / 100.0
else:
    num_abx = 1
    other_abx_res_rate = -1.0

abx_class = map_antibiotic_class(antibiotic)

input_df = pd.DataFrame([{
    'Antibiotic_clean': antibiotic.lower(),
    'Antibiotic_Class': abx_class,
    'Pathotype': pathotype,
    'Typing_Method_Clean': typing_method,
    'Testing_Standard_Clean': testing_standard,
    'Testing_Year': float(testing_year),
    'other_abx_res_rate': float(other_abx_res_rate),
    'num_abx_tested': int(num_abx)
}])

st.subheader('Selected Isolate Profile')
st.dataframe(input_df, use_container_width=True)

if model_loaded and st.button('Predict Resistance Phenotype', type='primary'):
    prob_resistant = float(model.predict_proba(input_df)[0][1])
    pred_label = 'Resistant' if prob_resistant >= 0.50 else 'Susceptible'
    col1, col2 = st.columns(2)
    col1.metric('Predicted Phenotype', pred_label)
    col2.metric('Resistance Probability', f'{prob_resistant * 100:.1f}%')
    if prob_resistant >= 0.50:
        st.warning(f'**High Resistance Risk ({prob_resistant*100:.1f}%):** Consider confirmatory phenotypic susceptibility testing or alternative antimicrobial classes per veterinary/clinical stewardship guidelines.')
    else:
        st.success(f'**Likely Susceptible ({(1 - prob_resistant)*100:.1f}% susceptibility probability):** Model predicts low resistance likelihood based on epidemiological and pharmacological priors.')

st.markdown('---')
st.caption('Research & Educational Prototype | Built by a DVM & Biomedical ML Researcher. Not intended to replace standard CLSI/EUCAST laboratory susceptibility testing.')
