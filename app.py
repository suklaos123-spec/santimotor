import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="ປະເມີນລາຄາລົດຈັກມືສອງ", page_icon="🏍️", layout="centered")

model_lr = joblib.load('model_lr.pkl')
model_knn = joblib.load('model_knn.pkl')
model_svr = joblib.load('model_svr.pkl')

st.title("ແບບຈໍາລອງປະເມີນລາຄາລົດຈັກມືສອງ")
st.caption("ລະບົບວິເຄາະ ແລະ ປະເມີນລາຄາອັດຕະໂນມັດດ້ວຍ Machine Learning")
st.write("")

brand_mapping = {
    "Honda Click": 0, "Honda PCX": 1, "Honda Scoopy": 2, "Honda Wave100": 3,
    "Honda Wave110i": 4, "Honda Wave125": 5, "Kawasaki Ninja250": 6, "Kawasaki Z250": 7,
    "Kawasaki Z300": 8, "Suzuki Bergman": 9, "Suzuki Raider": 10, "Suzuki Smash": 11,
    "Yamaha Fino": 12, "Yamaha Mio": 13, "Yamaha NMAX": 14, "Yamaha R15": 15
}
type_mapping = {"Automatic": 0, "manual": 1, "semi-automatic": 2}
condition_mapping = {"Excellent": 3, "Good": 2, "Fair": 1, "Old": 0}

with st.form("motorcycle_form", clear_on_submit=False):
    
    col1, col2 = st.columns(2)
    
    with col1:
        selected_brand = st.selectbox("ຍີ່ຫໍ້ ແລະ ລຸ້ນລົດ", list(brand_mapping.keys()))
        Brand_Model = brand_mapping[selected_brand]
        
        Year = st.number_input("ປີລົດ", 2010, 2025, 2015)
        selected_type = st.selectbox("ປະເພດລົດ", list(type_mapping.keys()))
        Type = type_mapping[selected_type]

    with col2:
        Engine_CC = st.number_input("ຂະໜາດເຄື່ອງຍົນ (CC)", 100, 300, 150)
        Mileage_km = st.number_input("ໄລຍະທາງ (km)", 0, 50000, 10000)
        selected_condition = st.selectbox("ສະພາບລົດ", list(condition_mapping.keys()))
        Condition = condition_mapping[selected_condition]
    
    st.write("")
    submit_button = st.form_submit_button("ຄິດໄລ່ລາຄາປະເມີນ", use_container_width=True)
if submit_button:
    input_data = pd.DataFrame({
        "Brand_Model": [Brand_Model],
        "Year": [Year],
        "Type": [Type],
        "Engine_CC": [Engine_CC],
        "Mileage_km": [Mileage_km],
        "Condition": [Condition]
    })
    lr_price = model_lr.predict(input_data)[0]
    knn_price = model_knn.predict(input_data)[0]
    svr_price = model_svr.predict(input_data)[0]
    
    st.write("")
    st.subheader("ຜົນການປະເມີນລາຄາ")
    st.info(f"**Linear Regression:** ${lr_price:,.2f}")
    st.success(f"**K-Nearest Neighbors:** ${knn_price:,.2f}")
    st.warning(f"**Support Vector Regression:** ${svr_price:,.2f}")