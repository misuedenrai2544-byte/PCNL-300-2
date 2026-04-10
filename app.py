import streamlit as st
import pandas as pd
import joblib

# 1. Nạp mô hình (Đảm bảo tên file khớp với file trên GitHub)
model = joblib.load("xgboost_pcnl_model.pkl")

st.title("Dự đoán sạch sỏi sau tán sỏi qua da (PCNL)")

# 2. Tạo các ô nhập liệu (BMI, HU, Stone Size...)
# (Phần này bạn đã viết trong các ô code trước)
bmi = st.number_input("Nhập BMI", value=20.0)
# ... thêm các input khác ...

if st.button("Dự đoán"):
    # 3. Tạo DataFrame dữ liệu
    input_df = pd.DataFrame({
        'BMI': [bmi],
        # ... điền đủ các cột mô hình yêu cầu ...
    })
    
    # 4. Dự đoán và hiển thị
    pred = model.predict(input_df)[0]
    proba = model.predict_proba(input_df)[0][1]
    
    if pred == 1:
        st.success("✅ Dự đoán: SẠCH SỎI")
    else:
        st.error("❌ Dự đoán: KHÔNG SẠCH SỎI")
        
    st.metric("Xác suất sạch sỏi", f"{proba*100:.1f}%")
