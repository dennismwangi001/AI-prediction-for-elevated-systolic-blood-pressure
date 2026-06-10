    # Make predictions based on selected model
    if selected_model == "Logistic Regression":
        proba = log_reg.predict_proba(input_df)[0, 1]
        prediction = 1 if proba >= 0.5 else 0
        model_used = "Logistic Regression"
        
    elif selected_model == "SVM":
        proba = svm.predict_proba(input_df)[0, 1]
        prediction = 1 if proba >= 0.5 else 0
        model_used = "Support Vector Machine"
        
    elif selected_model == "XGBoost":
        proba = xgb.predict_proba(input_df)[0, 1]
        prediction = 1 if proba >= 0.5 else 0
        model_used = "XGBoost"
        
    else:  # Ensemble
        proba_lr = log_reg.predict_proba(input_df)[0, 1]
        proba_svm = svm.predict_proba(input_df)[0, 1]
        proba_xgb = xgb.predict_proba(input_df)[0, 1]
        
        # Average probabilities
        proba = (proba_lr + proba_svm + proba_xgb) / 3
        prediction = 1 if proba >= 0.5 else 0
        model_used = "Ensemble (Average of all models)"
    
    # Display results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Risk Probability", f"{proba:.2%}")
    
    with col2:
        # FIXED: Removed [0] because prediction is now a single number
        risk_level = "HIGH" if prediction == 1 else "LOW"
        st.metric("Risk Category", risk_level)
    
    with col3:
        st.metric("Model Used", model_used.split()[0])
    
    # Visual indicator
    if prediction == 1:
        st.error(f"⚠️ **HIGH RISK**: This patient has a {proba:.1%} probability of elevated SBP (≥120 mmHg)")
        st.warning("""
        **Recommendations:**
        - Immediate blood pressure monitoring
        - Lifestyle modification counseling
        - Consider clinical intervention
        - Follow-up within 1-2 weeks
        """)
    else:
        st.success(f"✅ **LOW RISK**: This patient has a {proba:.1%} probability of elevated SBP")
        st.info("""
        **Recommendations:**
        - Routine monitoring
        - Maintain healthy lifestyle
        - Annual check-ups recommended
        """)
    
    # Show individual model predictions for ensemble
    if selected_model == "Ensemble (All Models)":
        st.markdown("---")
        st.subheader("📊 Individual Model Predictions")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Logistic Regression", f"{proba_lr:.2%}")
        
        with col2:
            st.metric("SVM", f"{proba_svm:.2%}")
        
        with col3:
            st.metric("XGBoost", f"{proba_xgb:.2%}")
