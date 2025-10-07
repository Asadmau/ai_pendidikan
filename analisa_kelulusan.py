import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

class GraduationPredictor:
    """
    Kelas untuk memprediksi kelulusan tepat waktu mahasiswa
    """
    
    def __init__(self, seed=42):
        self.seed = seed
        self.models = {}
        self.results = {}
        self.feature_importance = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def load_data(self, file_path):
        """Load dataset mahasiswa"""
        print("📁 Memuat dataset...")
        try:
            self.df = pd.read_excel(file_path)
            print(f"✅ Dataset loaded: {self.df.shape[0]} records, {self.df.shape[1]} features")
            
            # Cek target variable
            if 'tepat_waktu' not in self.df.columns:
                raise ValueError("Target variable 'tepat_waktu' tidak ditemukan")
                
            print(f"🎯 Target distribution: {self.df['tepat_waktu'].value_counts().to_dict()}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def preprocess_data(self):
        """Preprocessing data untuk modeling"""
        print("\n🔧 Preprocessing data...")
        
        # Buat copy dataframe
        df_processed = self.df.copy()
        
        # Handle missing values
        numeric_cols = df_processed.select_dtypes(include=[np.number]).columns
        df_processed[numeric_cols] = df_processed[numeric_cols].fillna(df_processed[numeric_cols].median())
        
        # Pilih features untuk modeling (hanya numeric untuk menghindari encoding issues)
        self.features = [
            # Akademik
            'ipk', 'ipk_semester_lalu', 'persentase_kehadiran', 'kehadiran_semester_lalu',
            'rata_rata_nilai_tugas', 'nilai_tugas_semester_lalu', 'rata_rata_nilai_uts', 'rata_rata_nilai_uas',
            'jumlah_sks_diambil', 'jumlah_sks_lulus', 'progress_sks', 'jumlah_mata_kuliah_ulang',
            
            # Psikologis
            'motivasi_belajar', 'tingkat_stres', 'manajemen_waktu', 'keteraturan_belajar', 'interaksi_sosial',
            
            # Aktivitas
            'jumlah_organisasi', 'frekuensi_perpustakaan', 'partisipasi_seminar',
            'frekuensi_konsultasi_dosen', 'penggunaan_platform_online',
            
            # Metrics
            'academic_health_index', 'risk_score', 'penurunan_ipk', 'penurunan_kehadiran', 'penurunan_nilai_tugas',
            
            # Demografi
            'semester_sekarang', 'tahun_masuk'
        ]
        
        # Filter hanya features yang ada dan numeric
        self.available_features = [f for f in self.features if f in df_processed.columns and 
                                 df_processed[f].dtype in [np.int64, np.float64]]
        print(f"📊 Available numeric features: {len(self.available_features)}")
        
        # Prepare feature matrix dan target
        self.X = df_processed[self.available_features]
        self.y = df_processed['tepat_waktu']
        
        print(f"✅ Preprocessing selesai. Shape: {self.X.shape}")
        
    def feature_selection(self, k=20):
        """Seleksi feature terpenting"""
        print(f"\n🎯 Seleksi {k} features terpenting...")
        
        selector = SelectKBest(score_func=f_classif, k=min(k, self.X.shape[1]))
        X_selected = selector.fit_transform(self.X, self.y)
        
        self.selected_features = self.X.columns[selector.get_support()].tolist()
        
        # Feature importance scores
        self.feature_scores = pd.DataFrame({
            'feature': self.X.columns,
            'score': selector.scores_,
            'p_value': selector.pvalues_
        }).sort_values('score', ascending=False)
        
        print("📈 Top 10 features:")
        for i, row in self.feature_scores.head(10).iterrows():
            print(f"   {row['feature']}: {row['score']:.2f}")
        
        self.X_selected = self.X[self.selected_features]
        
    def split_data(self, test_size=0.2):
        """Split data menjadi training dan testing sets"""
        print(f"\n📊 Splitting data (test_size={test_size})...")
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_selected, self.y, 
            test_size=test_size, 
            random_state=self.seed, 
            stratify=self.y
        )
        
        # Standardisasi features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"✅ Training set: {self.X_train.shape[0]} samples")
        print(f"✅ Test set: {self.X_test.shape[0]} samples")
        print(f"✅ Positive class in test: {self.y_test.mean():.2%}")
        
    def initialize_models(self):
        """Initialize machine learning models"""
        print("\n🤖 Initializing models...")
        
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=self.seed, class_weight='balanced'),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=self.seed, class_weight='balanced'),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=self.seed),
            'SVM': SVC(probability=True, random_state=self.seed, class_weight='balanced')
        }
        
        print(f"✅ {len(self.models)} models initialized")
        
    def train_models(self):
        """Train semua models dan evaluasi"""
        print("\n🎓 Training models...")
        
        self.results = {}
        
        for name, model in self.models.items():
            print(f"\n--- Training {name} ---")
            
            # Pilih data berdasarkan model
            if name == 'SVM':
                X_train, X_test = self.X_train_scaled, self.X_test_scaled
            else:
                X_train, X_test = self.X_train, self.X_test
            
            # Training
            model.fit(X_train, self.y_train)
            
            # Predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Evaluation metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            auc_score = roc_auc_score(self.y_test, y_pred_proba)
            
            # Cross-validation
            cv_scores = cross_val_score(model, X_train, self.y_train, cv=5, scoring='accuracy')
            
            # Classification report
            report = classification_report(self.y_test, y_pred, output_dict=True)
            
            # Simpan results
            self.results[name] = {
                'model': model,
                'accuracy': accuracy,
                'auc': auc_score,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_pred_proba,
                'classification_report': report
            }
            
            print(f"   Accuracy: {accuracy:.4f}")
            print(f"   AUC Score: {auc_score:.4f}")
            print(f"   CV Accuracy: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    def hyperparameter_tuning(self):
        """Hyperparameter tuning untuk model terbaik"""
        print("\n⚙️  Hyperparameter tuning...")
        
        # Pilih model terbaik berdasarkan CV score
        best_model_name = max(self.results, key=lambda x: self.results[x]['cv_mean'])
        print(f"Tuning best model: {best_model_name}")
        
        if best_model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
            
            grid_search = GridSearchCV(
                RandomForestClassifier(random_state=self.seed, class_weight='balanced'),
                param_grid,
                cv=5,
                scoring='accuracy',
                n_jobs=-1
            )
            
            grid_search.fit(self.X_train, self.y_train)
            
            self.best_model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
            
            print(f"✅ Best parameters: {grid_search.best_params_}")
            print(f"✅ Best CV score: {grid_search.best_score_:.4f}")
            
            # Evaluate tuned model
            y_pred_tuned = self.best_model.predict(self.X_test)
            y_pred_proba_tuned = self.best_model.predict_proba(self.X_test)[:, 1]
            
            accuracy_tuned = accuracy_score(self.y_test, y_pred_tuned)
            auc_tuned = roc_auc_score(self.y_test, y_pred_proba_tuned)
            
            print(f"✅ Tuned model accuracy: {accuracy_tuned:.4f}")
            print(f"✅ Tuned model AUC: {auc_tuned:.4f}")
            
            self.results['Random Forest Tuned'] = {
                'model': self.best_model,
                'accuracy': accuracy_tuned,
                'auc': auc_tuned,
                'predictions': y_pred_tuned,
                'probabilities': y_pred_proba_tuned
            }
    
    def evaluate_models(self):
        """Evaluasi dan bandingkan semua models"""
        print("\n📊 Model Comparison:")
        print("=" * 80)
        
        comparison_data = []
        for name, result in self.results.items():
            comparison_data.append({
                'Model': name,
                'Accuracy': result['accuracy'],
                'AUC Score': result['auc'],
                'CV Accuracy': result.get('cv_mean', result['accuracy']),
                'CV Std': result.get('cv_std', 0),
                'Precision': result['classification_report']['weighted avg']['precision'],
                'Recall': result['classification_report']['weighted avg']['recall'],
                'F1-Score': result['classification_report']['weighted avg']['f1-score']
            })
        
        self.comparison_df = pd.DataFrame(comparison_data).sort_values('CV Accuracy', ascending=False)
        print(self.comparison_df.round(4).to_string(index=False))
        
        # Tentukan model terbaik
        self.best_model_name = self.comparison_df.iloc[0]['Model']
        self.best_model = self.results[self.best_model_name]['model']
        
        print(f"\n🏆 BEST MODEL: {self.best_model_name}")
        
    def plot_results(self):
        """Visualisasi hasil modeling"""
        print("\n📈 Creating visualizations...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Model Performance and Feature Analysis', fontsize=16, fontweight='bold')
        
        # 1. Model Comparison
        axes[0, 0].bar(self.comparison_df['Model'], self.comparison_df['Accuracy'], 
                      color='skyblue', alpha=0.7, label='Accuracy')
        axes[0, 0].bar(self.comparison_df['Model'], self.comparison_df['AUC Score'], 
                      color='lightcoral', alpha=0.7, label='AUC Score')
        axes[0, 0].set_title('Model Performance Comparison')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Feature Importance
        if hasattr(self.best_model, 'feature_importances_'):
            feature_imp = pd.DataFrame({
                'feature': self.selected_features,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=True).tail(15)
            
            axes[0, 1].barh(feature_imp['feature'], feature_imp['importance'])
            axes[0, 1].set_title('Top 15 Feature Importance (Random Forest)')
            axes[0, 1].set_xlabel('Importance')
        
        # 3. Confusion Matrix untuk model terbaik
        best_predictions = self.results[self.best_model_name]['predictions']
        cm = confusion_matrix(self.y_test, best_predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 2])
        axes[0, 2].set_title(f'Confusion Matrix - {self.best_model_name}')
        axes[0, 2].set_xlabel('Predicted')
        axes[0, 2].set_ylabel('Actual')
        
        # 4. ROC Curves
        for name, result in self.results.items():
            if 'probabilities' in result:
                fpr, tpr, _ = precision_recall_curve(self.y_test, result['probabilities'])
                axes[1, 0].plot(fpr, tpr, label=name, linewidth=2)
        
        axes[1, 0].plot([0, 1], [0, 1], 'k--', alpha=0.5)
        axes[1, 0].set_title('Precision-Recall Curve')
        axes[1, 0].set_xlabel('Recall')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. Feature Correlation dengan Target
        correlation_with_target = self.X_selected.corrwith(self.y).sort_values(ascending=False)
        top_corr = correlation_with_target.head(10)
        axes[1, 1].barh(range(len(top_corr)), top_corr.values)
        axes[1, 1].set_yticks(range(len(top_corr)))
        axes[1, 1].set_yticklabels(top_corr.index)
        axes[1, 1].set_title('Top 10 Features Correlation with Target')
        axes[1, 1].set_xlabel('Correlation Coefficient')
        
        # 6. Class Distribution
        class_dist = self.y.value_counts()
        axes[1, 2].pie(class_dist.values, labels=['Tepat Waktu', 'Terlambat/Berisiko'], 
                      autopct='%1.1f%%', colors=['lightgreen', 'lightcoral'])
        axes[1, 2].set_title('Target Variable Distribution')
        
        plt.tight_layout()
        plt.savefig('graduation_prediction_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_insights(self):
        """Generate insights dan rekomendasi"""
        print("\n💡 Generating Insights and Recommendations...")
        print("=" * 60)
        
        # Feature importance analysis
        if hasattr(self.best_model, 'feature_importances_'):
            feature_imp = pd.DataFrame({
                'feature': self.selected_features,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n🎯 TOP 5 FACTORS INFLUENCING TIMELY GRADUATION:")
            for i, row in feature_imp.head(5).iterrows():
                print(f"   {i+1}. {row['feature']}: {row['importance']:.3f}")
        
        # Performance metrics
        best_result = self.results[self.best_model_name]
        accuracy = best_result['accuracy']
        auc_score = best_result['auc']
        
        print(f"\n📊 MODEL PERFORMANCE:")
        print(f"   • Accuracy: {accuracy:.2%}")
        print(f"   • AUC Score: {auc_score:.3f}")
        print(f"   • Best Model: {self.best_model_name}")
        
        # Business insights
        high_risk_students = len(self.df[self.df['tepat_waktu'] == 0])
        total_students = len(self.df)
        
        print(f"\n🚨 RISK ANALYSIS:")
        print(f"   • Total Mahasiswa: {total_students}")
        print(f"   • Berisiko Tidak Tepat Waktu: {high_risk_students} ({high_risk_students/total_students:.1%})")
        
        # Rekomendasi
        print(f"\n🎓 RECOMMENDATIONS:")
        recommendations = [
            "Fokus pada peningkatan IPK dan konsistensi kehadiran",
            "Program tutoring untuk mahasiswa dengan IPK < 3.0", 
            "Monitoring ketat untuk mahasiswa dengan risk_score > 0.6",
            "Konseling akademik untuk mahasiswa dengan penurunan performa",
            "Intervensi dini berdasarkan prediksi model"
        ]
        
        for i, reco in enumerate(recommendations, 1):
            print(f"   {i}. {reco}")
    
    def predict_new_students(self, new_data):
        """Prediksi untuk data baru - VERSION FIXED"""
        print("\n🔮 Predicting new students...")
        
        try:
            # Pastikan hanya menggunakan features numeric yang ada di training
            available_features = [f for f in self.selected_features if f in new_data.columns]
            X_new = new_data[available_features].copy()
            
            # Handle missing values
            X_new = X_new.fillna(self.X_train[available_features].median())
            
            # Scale features jika diperlukan
            if isinstance(self.best_model, SVC):
                X_new_scaled = self.scaler.transform(X_new)
            else:
                X_new_scaled = X_new
            
            # Predict
            predictions = self.best_model.predict(X_new_scaled)
            probabilities = self.best_model.predict_proba(X_new_scaled)[:, 1]
            
            results = pd.DataFrame({
                'tepat_waktu_pred': predictions,
                'confidence': probabilities,
                'risk_level': np.where(probabilities > 0.7, 'Low', 
                                     np.where(probabilities > 0.3, 'Medium', 'High'))
            })
            
            print("✅ Predictions completed successfully")
            return results
            
        except Exception as e:
            print(f"❌ Error in prediction: {e}")
            return None
    
    def create_sample_prediction_data(self, n_samples=5):
        """Buat sample data untuk prediksi demo"""
        print("\n🎲 Creating sample prediction data...")
        
        # Ambil sample dari data test
        sample_indices = self.X_test.index[:n_samples]
        sample_data = self.X_selected.loc[sample_indices].copy()
        
        # Tambahkan sedikit variasi untuk membuatnya "baru"
        for col in sample_data.columns:
            if sample_data[col].dtype in [np.int64, np.float64]:
                # Tambahkan noise kecil
                noise = np.random.normal(0, 0.1, len(sample_data))
                sample_data[col] = sample_data[col] + noise
        
        return sample_data
    
    def run_pipeline(self, data_path):
        """Jalankan seluruh pipeline prediksi"""
        print("🎓 STARTING GRADUATION PREDICTION PIPELINE")
        print("=" * 60)
        
        # Step 1: Load data
        if not self.load_data(data_path):
            return
        
        # Step 2: Preprocessing
        self.preprocess_data()
        
        # Step 3: Feature selection
        self.feature_selection(k=20)
        
        # Step 4: Split data
        self.split_data()
        
        # Step 5: Initialize models
        self.initialize_models()
        
        # Step 6: Train models
        self.train_models()
        
        # Step 7: Hyperparameter tuning
        self.hyperparameter_tuning()
        
        # Step 8: Evaluate models
        self.evaluate_models()
        
        # Step 9: Visualizations
        self.plot_results()
        
        # Step 10: Insights
        self.generate_insights()
        
        # Step 11: Demo predictions dengan data yang aman
        print("\n" + "=" * 50)
        print("DEMO: Predicting sample students")
        print("=" * 50)
        
        sample_data = self.create_sample_prediction_data(5)
        predictions = self.predict_new_students(sample_data)
        
        if predictions is not None:
            print("\nSample predictions:")
            print(predictions)
            
            # Tampilkan dengan data asli untuk konteks
            sample_results = pd.DataFrame({
                'actual_ipk': self.df.loc[sample_data.index, 'ipk'],
                'actual_kehadiran': self.df.loc[sample_data.index, 'persentase_kehadiran'],
                'prediction': predictions['tepat_waktu_pred'],
                'confidence': predictions['confidence'],
                'risk_level': predictions['risk_level']
            })
            print("\nDetailed results:")
            print(sample_results)
        
        print("\n" + "=" * 60)
        print("✅ PREDICTION PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 60)

# ===== EKSEKUSI =====
def main():
    """Fungsi utama"""
    
    # Inisialisasi predictor
    predictor = GraduationPredictor(seed=42)
    
    # Jalankan pipeline
    data_file = 'dataset_mahasiswa_komprehensif.xlsx'  # Ganti dengan path file Anda
    predictor.run_pipeline(data_file)

if __name__ == "__main__":
    main()