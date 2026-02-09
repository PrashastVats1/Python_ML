# Pipeline Inspection Script
# Run this to understand your pipeline structure

import pandas as pd
from joblib import load
import pprint

# Load your pipeline
try:
    pipeline = load("model/titanic_pipeline.pkl")
    print("✅ Pipeline loaded successfully!")
    
    # 1. View pipeline steps
    print("\n" + "="*60)
    print("📋 PIPELINE STEPS:")
    print("="*60)
    for i, (name, step) in enumerate(pipeline.steps):
        print(f"Step {i+1}: {name}")
        print(f"   Type: {type(step).__name__}")
        print(f"   Object: {step}")
        print("-" * 40)
    
    # 2. Check what features the pipeline expects
    print("\n" + "="*60)
    print("🔍 PIPELINE FEATURE EXPECTATIONS:")
    print("="*60)
    
    if hasattr(pipeline, 'feature_names_in_'):
        print("Expected input features:")
        for i, feature in enumerate(pipeline.feature_names_in_):
            print(f"  {i+1}. {feature}")
    else:
        print("⚠️  Pipeline doesn't have 'feature_names_in_' attribute")
    
    # 3. Check if pipeline has classes (for classification)
    if hasattr(pipeline, 'classes_'):
        print(f"\nTarget classes: {pipeline.classes_}")
    
    # 4. Get more detailed info about each step
    print("\n" + "="*60)
    print("🔧 DETAILED STEP INFORMATION:")
    print("="*60)
    
    for i, (name, step) in enumerate(pipeline.steps):
        print(f"\n--- Step {i+1}: {name} ---")
        
        # For preprocessor (ColumnTransformer)
        if hasattr(step, 'transformers_'):
            print("  This is a ColumnTransformer with transformers:")
            for trans_name, transformer, columns in step.transformers_:
                print(f"    - {trans_name}: {type(transformer).__name__}")
                print(f"      Columns: {columns}")
        
        # For models
        elif hasattr(step, 'fit'):
            print(f"  This is a model: {type(step).__name__}")
            if hasattr(step, 'get_params'):
                params = step.get_params()
                print("  Key parameters:")
                for key, value in list(params.items())[:5]:  # Show first 5 params
                    print(f"    {key}: {value}")
                if len(params) > 5:
                    print(f"    ... and {len(params)-5} more parameters")
    
    # 5. Test with sample data to see what the pipeline expects
    print("\n" + "="*60)
    print("🧪 TESTING PIPELINE INPUT REQUIREMENTS:")
    print("="*60)
    
    # Load a small sample of your data
    try:
        df_sample = pd.read_csv("data/titanic_cleaned.csv").head(3)
        df_sample = df_sample.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"])
        
        # Handle missing values
        df_sample['Age'].fillna(df_sample['Age'].median(), inplace=True)
        df_sample['Embarked'].fillna('S', inplace=True)  # Most common value
        
        X_sample = df_sample.drop("Survived", axis=1)
        
        print("Sample data columns:", X_sample.columns.tolist())
        print("Sample data shape:", X_sample.shape)
        print("\nSample data:")
        print(X_sample.head())
        
        # Try to predict with sample data
        try:
            predictions = pipeline.predict(X_sample)
            print(f"\n✅ Pipeline accepts this data format!")
            print(f"Sample predictions: {predictions}")
            
            if hasattr(pipeline, 'predict_proba'):
                probabilities = pipeline.predict_proba(X_sample)
                print(f"Sample probabilities: {probabilities}")
                
        except Exception as e:
            print(f"\n❌ Pipeline error with this data format:")
            print(f"Error: {e}")
            
    except Exception as e:
        print(f"Could not load sample data: {e}")

except FileNotFoundError:
    print("❌ Pipeline file not found!")
    print("Make sure 'model/titanic_pipeline.pkl' exists in your directory")
    
except Exception as e:
    print(f"❌ Error loading pipeline: {e}")

# Optional: If you want to see the raw pipeline object
print("\n" + "="*60)
print("🔍 RAW PIPELINE OBJECT:")
print("="*60)
try:
    pipeline = load("model/titanic_pipeline.pkl")
    print("Pipeline type:", type(pipeline))
    print("Pipeline object:")
    pprint.pprint(pipeline, depth=2)
except:
    print("Could not display raw pipeline object")