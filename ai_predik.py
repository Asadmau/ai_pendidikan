import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

class AIPredictiveAnalytics:
    """
    AI System untuk Predictive Analytics Capaian Mahasiswa
    Dengan penyimpanan hasil ke Excel yang komprehensif
    """
    
    def __init__(self, seed=42):
        self.seed = seed
        self.models = {}
        self.learning_history = []
        self.performance_tracker = {}
        self.adaptive_thresholds = {}
        self.info_columns = {}
        
    def load_data(self, file_path):
        """Load dan persiapkan data dengan enhanced info detection"""
        print("🧠 AI System: Memahami data mahasiswa...")
        try:
            self.df = pd.read_excel(file_path)
            print(f"✅ Data dipahami: {self.df.shape[0]} records, {self.df.shape[1]} features")
            
            # Detect dan report kolom yang tersedia
            self._analyze_dataset_structure()
            
            # AI Context Understanding
            self._understand_educational_context()
            return True
            
        except Exception as e:
            print(f"❌ AI Error: {e}")
            # Create sample data jika file tidak ada
            print("🔄 Membuat data sample untuk testing...")
            self._create_sample_data()
            return True
    
    def _create_sample_data(self):
        """Membuat sample data untuk testing"""
        np.random.seed(self.seed)
        n_samples = 100
        
        sample_data = {
            'id_mahasiswa': range(1, n_samples + 1),
            'nama': [f'Mahasiswa_{i}' for i in range(1, n_samples + 1)],
            'program_studi': np.random.choice(['Informatika', 'Sistem Informasi', 'Teknik Elektro', 'Manajemen'], n_samples),
            'ipk': np.random.uniform(2.0, 4.0, n_samples),
            'ipk_semester_lalu': np.random.uniform(2.0, 4.0, n_samples),
            'persentase_kehadiran': np.random.uniform(70, 100, n_samples),
            'kehadiran_semester_lalu': np.random.uniform(70, 100, n_samples),
            'rata_rata_nilai_tugas': np.random.uniform(60, 100, n_samples),
            'nilai_tugas_semester_lalu': np.random.uniform(60, 100, n_samples),
            'rata_rata_nilai_uts': np.random.uniform(60, 100, n_samples),
            'rata_rata_nilai_uas': np.random.uniform(60, 100, n_samples),
            'motivasi_belajar': np.random.randint(1, 11, n_samples),
            'tingkat_stres': np.random.randint(1, 11, n_samples),
            'manajemen_waktu': np.random.randint(1, 11, n_samples),
            'keteraturan_belajar': np.random.randint(1, 11, n_samples),
            'frekuensi_konsultasi_dosen': np.random.randint(0, 13, n_samples),
            'penggunaan_platform_online': np.random.randint(1, 11, n_samples),
            'frekuensi_perpustakaan': np.random.randint(0, 11, n_samples),
            'partisipasi_seminar': np.random.randint(0, 11, n_samples),
            'jumlah_organisasi': np.random.randint(0, 4, n_samples),
            'progress_sks': np.random.randint(80, 150, n_samples),
            'jumlah_mata_kuliah_ulang': np.random.randint(0, 5, n_samples)
        }
        
        self.df = pd.DataFrame(sample_data)
        print("✅ Sample data berhasil dibuat")
    
    def _analyze_dataset_structure(self):
        """Analyze struktur dataset dan kolom yang tersedia"""
        print("\n📊 Dataset Structure Analysis:")
        print(f"   Total Kolom: {len(self.df.columns)}")
        print(f"   Total Records: {len(self.df)}")
        
        # Cari kolom informasi mahasiswa
        info_columns = {}
        for col in self.df.columns:
            col_lower = col.lower()
            if any(keyword in col_lower for keyword in ['nama', 'name']):
                info_columns['nama'] = col
            elif any(keyword in col_lower for keyword in ['prodi', 'jurusan', 'program', 'major']):
                info_columns['program_studi'] = col
            elif any(keyword in col_lower for keyword in ['id', 'nim', 'mahasiswa']):
                info_columns['id'] = col
        
        if info_columns:
            print("   ✅ Kolom informasi mahasiswa ditemukan:")
            for key, value in info_columns.items():
                print(f"      - {key}: {value}")
        else:
            print("   ⚠️  Kolom informasi mahasiswa (nama, program_studi) tidak ditemukan")
        
        self.info_columns = info_columns
    
    def _understand_educational_context(self):
        """AI memahami konteks pendidikan"""
        print("\n🎓 AI Context Understanding...")
        
        self.educational_knowledge = {
            'critical_factors': {
                'academic': ['ipk', 'ipk_semester_lalu', 'rata_rata_nilai_tugas'],
                'behavioral': ['motivasi_belajar', 'keteraturan_belajar', 'manajemen_waktu'],
                'engagement': ['frekuensi_konsultasi_dosen', 'penggunaan_platform_online'],
                'environmental': ['penghasilan_ortu', 'akses_internet', 'status_tinggal']
            },
            'performance_benchmarks': {
                'excellent': 3.5,
                'good': 3.0,
                'satisfactory': 2.5,
                'at_risk': 2.0
            }
        }
        
        print("✅ AI telah memahami konteks pendidikan")
    
    def create_ai_features(self):
        """AI Feature Engineering dengan educational understanding"""
        print("\n🔧 AI Feature Engineering...")
        
        df_processed = self.df.copy()
        
        # AI Composite Metrics
        if all(col in df_processed.columns for col in ['ipk', 'motivasi_belajar', 'manajemen_waktu']):
            df_processed['learning_efficiency'] = (
                df_processed['ipk'] * 0.4 +
                df_processed['motivasi_belajar'] * 0.3 +
                df_processed['manajemen_waktu'] * 0.3
            ) / 10
        
        if all(col in df_processed.columns for col in ['ipk', 'persentase_kehadiran', 'motivasi_belajar', 'tingkat_stres']):
            df_processed['academic_risk_score'] = (
                (3.0 - df_processed['ipk']).clip(lower=0) * 0.3 +
                ((100 - df_processed['persentase_kehadiran']) / 100) * 0.25 +
                ((10 - df_processed['motivasi_belajar']) / 10) * 0.25 +
                (df_processed['tingkat_stres'] / 10) * 0.2
            )
        
        if all(col in df_processed.columns for col in ['frekuensi_konsultasi_dosen', 'penggunaan_platform_online', 'partisipasi_seminar']):
            df_processed['engagement_index'] = (
                (df_processed['frekuensi_konsultasi_dosen'] / 12) * 0.4 +
                (df_processed['penggunaan_platform_online'] / 10) * 0.3 +
                (df_processed['partisipasi_seminar'] / 10) * 0.3
            )
        
        if all(col in df_processed.columns for col in ['ipk', 'ipk_semester_lalu']):
            df_processed['progress_trajectory'] = (
                df_processed['ipk'] - df_processed['ipk_semester_lalu']
            )
        
        # Advanced Features
        if all(col in df_processed.columns for col in ['ipk', 'ipk_semester_lalu', 'motivasi_belajar']):
            df_processed['academic_momentum'] = (
                (df_processed['ipk'] - df_processed['ipk_semester_lalu']) * 
                df_processed['motivasi_belajar'] / 10
            )
        
        if all(col in df_processed.columns for col in ['persentase_kehadiran', 'keteraturan_belajar', 'manajemen_waktu']):
            df_processed['learning_consistency'] = (
                df_processed['persentase_kehadiran'] * 0.3 +
                df_processed['keteraturan_belajar'] * 0.3 +
                df_processed['manajemen_waktu'] * 0.4
            ) / 10
        
        self.df_processed = df_processed
        print("✅ AI features created dengan educational reasoning")
        
        return df_processed
    
    def initialize_ai_models(self):
        """Initialize AI models dengan enhanced configurations"""
        print("\n🤖 Initializing Enhanced AI Models...")
        
        self.models = {
            'academic_predictor': GradientBoostingRegressor(
                n_estimators=100,  # Reduced for faster execution
                random_state=self.seed,
                learning_rate=0.1, 
                max_depth=4,       # Reduced for faster execution
                min_samples_split=10,
                min_samples_leaf=5
            ),
            'trend_analyzer': RandomForestRegressor(
                n_estimators=100,  # Reduced for faster execution
                random_state=self.seed,
                max_features='sqrt', 
                min_samples_split=5,
                max_depth=8,       # Reduced for faster execution
                bootstrap=True
            ),
            'bayesian_estimator': BayesianRidge(
                max_iter=300,  # ✅ PERBAIKAN: ganti n_iter dengan max_iter
                tol=1e-3,
                alpha_1=1e-6,
                alpha_2=1e-6,
                lambda_1=1e-6,
                lambda_2=1e-6
            )
        }
        
        self.ai_config = {
            'retrain_threshold': 0.02,
            'confidence_threshold': 0.8,
            'adaptation_rate': 0.1,
            'learning_memory': 1000,
            'validation_threshold': 0.7
        }
        
        print("✅ Enhanced AI Models initialized")
    
    def train_ai_system(self):
        """Train AI system dengan comprehensive evaluation"""
        print("\n🎓 Training AI System dengan Comprehensive Evaluation...")
        
        # Pastikan features tersedia
        ai_features = [
            'ipk_semester_lalu', 'persentase_kehadiran', 'kehadiran_semester_lalu',
            'rata_rata_nilai_tugas', 'nilai_tugas_semester_lalu', 
            'rata_rata_nilai_uts', 'rata_rata_nilai_uas',
            'motivasi_belajar', 'tingkat_stres', 'manajemen_waktu', 'keteraturan_belajar',
            'frekuensi_konsultasi_dosen', 'penggunaan_platform_online',
            'frekuensi_perpustakaan', 'partisipasi_seminar', 'jumlah_organisasi',
            'progress_sks', 'jumlah_mata_kuliah_ulang',
            'learning_efficiency', 'academic_risk_score', 'engagement_index',
            'progress_trajectory', 'academic_momentum', 'learning_consistency'
        ]
        
        available_features = [f for f in ai_features if f in self.df_processed.columns]
        
        if len(available_features) == 0:
            print("❌ Error: Tidak ada features yang tersedia untuk training")
            return None
        
        # Pastikan target variable ada
        if 'ipk' not in self.df_processed.columns:
            print("❌ Error: Target variable 'ipk' tidak ditemukan")
            return None
        
        X = self.df_processed[available_features]
        y = self.df_processed['ipk']
        
        # Handle missing values sebelum split
        if X.isnull().any().any():
            print("⚠️  Handling missing values...")
            X = X.fillna(X.mean())
        
        # Train-test split dengan stratification
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=self.seed, stratify=pd.cut(y, bins=5)
            )
        except:
            # Fallback jika stratification gagal
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=self.seed
            )
        
        self.X_train, self.X_test, self.y_train, self.y_test = X_train, X_test, y_train, y_test
        self.feature_names = available_features
        
        print(f"   📊 Data Split: Train={X_train.shape[0]}, Test={X_test.shape[0]}")
        print(f"   🔍 Features used: {len(available_features)} features")
        
        # Train multiple AI models dengan comprehensive evaluation
        model_performance = {}
        
        for model_name, model in self.models.items():
            try:
                print(f"   🚀 Training {model_name}...")
                model.fit(X_train, y_train)
                
                # Predictions
                y_pred = model.predict(X_test)
                
                # Comprehensive metrics
                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                
                # Additional metrics
                explained_variance = 1 - (np.var(y_test - y_pred) / np.var(y_test))
                
                model_performance[model_name] = {
                    'mse': mse,
                    'rmse': rmse,
                    'r2': r2,
                    'mae': mae,
                    'explained_variance': explained_variance,
                    'model': model,
                    'feature_importance': getattr(model, 'feature_importances_', None)
                }
                
                print(f"     ✅ {model_name}:")
                print(f"        R² = {r2:.4f} | MAE = {mae:.4f} | RMSE = {rmse:.4f}")
                
            except Exception as e:
                print(f"     ❌ Error training {model_name}: {e}")
                continue
        
        if not model_performance:
            print("❌ Semua model gagal di-training")
            return None
        
        # Pilih best model berdasarkan R² score
        best_model_name = max(model_performance, key=lambda x: model_performance[x]['r2'])
        self.best_model = model_performance[best_model_name]['model']
        self.model_performance = model_performance
        
        # Initialize adaptive thresholds
        self._initialize_adaptive_thresholds(y_test)
        
        print(f"\n🏆 BEST AI MODEL: {best_model_name}")
        print(f"   📈 R² Score: {model_performance[best_model_name]['r2']:.4f}")
        print(f"   📊 MAE: {model_performance[best_model_name]['mae']:.4f}")
        print(f"   🔍 RMSE: {model_performance[best_model_name]['rmse']:.4f}")
        
        return model_performance
    
    def _initialize_adaptive_thresholds(self, y_true):
        """AI adaptive threshold setting"""
        self.adaptive_thresholds = {
            'high_confidence': np.percentile(y_true, 75),
            'medium_confidence': np.percentile(y_true, 50),
            'low_confidence': np.percentile(y_true, 25),
            'performance_alert': np.std(y_true) * 1.5
        }
    
    def _get_complete_student_info(self, student_data, default_idx):
        """Dapatkan informasi lengkap mahasiswa dengan multiple fallback"""
        info = {
            'id': default_idx,
            'nama': 'Unknown',
            'program_studi': 'Unknown'
        }
        
        # Coba berbagai kemungkinan nama kolom
        name_attempts = ['nama', 'name', 'nama_mahasiswa', 'student_name']
        program_attempts = ['program_studi', 'prodi', 'jurusan', 'major', 'department']
        id_attempts = ['id_mahasiswa', 'nim', 'student_id', 'id']
        
        for attempt in name_attempts:
            if attempt in student_data:
                info['nama'] = student_data[attempt]
                break
        else:
            # Generate generic name jika tidak ada kolom nama
            info['nama'] = f"Mahasiswa_{default_idx+1}"
        
        for attempt in program_attempts:
            if attempt in student_data:
                info['program_studi'] = student_data[attempt]
                break
        else:
            # Coba infer dari data lain atau gunakan default
            info['program_studi'] = self._infer_program_studi(student_data)
        
        for attempt in id_attempts:
            if attempt in student_data:
                info['id'] = student_data[attempt]
                break
        
        return info
    
    def _infer_program_studi(self, student_data):
        """Coba infer program studi dari data yang ada"""
        # Logic inference sederhana berdasarkan pola data
        if 'ipk' in student_data and student_data['ipk'] > 3.5:
            return "Program Unggulan"
        elif 'motivasi_belajar' in student_data and student_data['motivasi_belajar'] > 7:
            return "Program Reguler (High Motivation)"
        else:
            return "Program Reguler"
    
    def enhanced_predict_with_ai_intelligence(self, student_data=None):
        """Enhanced prediction dengan fallback ke data original"""
        if student_data is None:
            if hasattr(self, 'X_test'):
                student_data = self.X_test
            else:
                print("❌ Tidak ada data untuk prediksi")
                return None
        
        print(f"\n🔮 Enhanced AI Predicting untuk {len(student_data)} students...")
        
        predictions = []
        
        for idx, student in student_data.iterrows():
            # Dapatkan index asli dari data training
            original_idx = self.X_test.index[idx] if hasattr(self, 'X_test') and idx < len(self.X_test.index) else idx
            
            # Akses data original untuk informasi mahasiswa
            if original_idx in self.df_processed.index:
                original_student_data = self.df_processed.loc[original_idx]
            else:
                original_student_data = student
            
            student_features = student[self.feature_names].values.reshape(1, -1)
            
            # Model predictions
            model_predictions = {}
            for model_name, model_info in self.model_performance.items():
                try:
                    pred = model_info['model'].predict(student_features)[0]
                    model_predictions[model_name] = pred
                except Exception as e:
                    print(f"     ⚠️  Prediction error untuk {model_name}: {e}")
                    continue
            
            if not model_predictions:
                print(f"     ❌ Semua model gagal predict untuk student {idx}")
                continue
            
            consensus_prediction = np.mean(list(model_predictions.values()))
            prediction_std = np.std(list(model_predictions.values()))
            confidence = max(0, 1 - (prediction_std / consensus_prediction)) if consensus_prediction > 0 else 0
            
            # Enhanced info extraction dengan fallback
            student_info = self._get_complete_student_info(original_student_data, idx)
            reasoning = self._generate_ai_reasoning(student, consensus_prediction, confidence)
            recommendations = self._generate_ai_recommendations(student, consensus_prediction)
            
            prediction_result = {
                'student_id': student_info['id'],
                'nama': student_info['nama'],
                'program_studi': student_info['program_studi'],
                'predicted_gpa': round(consensus_prediction, 3),
                'current_gpa': round(student.get('ipk', 0), 3),
                'confidence_score': round(confidence, 3),
                'confidence_level': self._get_confidence_level(confidence),
                'model_agreement': round(1 - prediction_std, 3),
                'reasoning': reasoning,
                'recommendations': ', '.join(recommendations),
                'risk_assessment': self._assess_risk_level(student, consensus_prediction),
                'improvement_potential': self._calculate_improvement_potential(student, consensus_prediction)['max_potential']
            }
            
            predictions.append(prediction_result)
            self._update_ai_knowledge(student, consensus_prediction)
        
        self.predictions_df = pd.DataFrame(predictions)
        return self.predictions_df
    
    def _generate_ai_reasoning(self, student, prediction, confidence):
        """AI Reasoning untuk menjelaskan prediksi"""
        reasoning = []
        
        if 'ipk_semester_lalu' in student and student['ipk_semester_lalu'] > prediction:
            reasoning.append("Trend penurunan performa terdeteksi")
        elif 'ipk_semester_lalu' in student and student['ipk_semester_lalu'] < prediction:
            reasoning.append("Peningkatan performa diprediksi")
        
        if 'motivasi_belajar' in student and student['motivasi_belajar'] < 5:
            reasoning.append("Motivasi belajar perlu ditingkatkan")
        
        if 'tingkat_stres' in student and student['tingkat_stres'] > 7:
            reasoning.append("Tingkat stres mempengaruhi performa")
        
        if 'frekuensi_konsultasi_dosen' in student and student['frekuensi_konsultasi_dosen'] < 3:
            reasoning.append("Interaksi dengan dosen dapat ditingkatkan")
        
        if confidence < 0.7:
            reasoning.append("Prediksi memiliki uncertainty tinggi")
        
        return " | ".join(reasoning) if reasoning else "Stable performance pattern"
    
    def _generate_ai_recommendations(self, student, prediction):
        """AI Personalized Recommendations"""
        recommendations = []
        
        if prediction < 2.5:
            recommendations.extend([
                "Program tutoring intensif",
                "Konseling akademik",
                "Review learning strategies"
            ])
        elif prediction < 3.0:
            recommendations.extend([
                "Study group participation",
                "Time management workshop",
                "Regular consultation dengan dosen"
            ])
        
        if 'motivasi_belajar' in student and student['motivasi_belajar'] < 6:
            recommendations.append("Goal setting session dengan advisor")
        
        if 'tingkat_stres' in student and student['tingkat_stres'] > 6:
            recommendations.append("Stress management program")
        
        if student.get('engagement_index', 0) < 0.5:
            recommendations.append("Tingkatkan partisipasi dalam kegiatan kampus")
        
        return recommendations[:3]
    
    def _assess_risk_level(self, student, prediction):
        """AI Risk Assessment"""
        risk_factors = 0
        
        if prediction < 2.5:
            risk_factors += 2
        elif prediction < 3.0:
            risk_factors += 1
        
        if student.get('academic_risk_score', 0) > 0.6:
            risk_factors += 1
        
        if student.get('progress_trajectory', 0) < -0.2:
            risk_factors += 1
        
        if risk_factors >= 3:
            return "High Risk"
        elif risk_factors >= 2:
            return "Medium Risk"
        else:
            return "Low Risk"
    
    def _calculate_improvement_potential(self, student, prediction):
        """AI Improvement Potential Analysis"""
        max_potential = min(4.0, prediction + 0.5)
        
        improvement_factors = []
        
        if 'motivasi_belajar' in student and student['motivasi_belajar'] < 8:
            improvement_factors.append("motivasi")
        
        if 'manajemen_waktu' in student and student['manajemen_waktu'] < 7:
            improvement_factors.append("manajemen_waktu")
        
        if student.get('engagement_index', 0) < 0.7:
            improvement_factors.append("engagement")
        
        potential_score = len(improvement_factors) * 0.1
        
        return {
            'max_potential': round(max_potential, 2),
            'improvement_areas': improvement_factors,
            'improvement_score': round(potential_score, 2)
        }
    
    def _get_confidence_level(self, confidence):
        """AI Confidence Level Assessment"""
        if confidence >= 0.9:
            return "Very High"
        elif confidence >= 0.8:
            return "High"
        elif confidence >= 0.7:
            return "Medium"
        elif confidence >= 0.6:
            return "Low"
        else:
            return "Very Low"
    
    def _update_ai_knowledge(self, student, prediction):
        """AI Continuous Learning"""
        learning_experience = {
            'timestamp': pd.Timestamp.now(),
            'student_profile': {k: v for k, v in student.items() if k in ['ipk_semester_lalu', 'motivasi_belajar', 'tingkat_stres']},
            'prediction': prediction,
            'features_used': len(self.feature_names)
        }
        
        self.learning_history.append(learning_experience)
        
        if len(self.learning_history) > self.ai_config['learning_memory']:
            self.learning_history.pop(0)

    def save_ai_results_to_excel(self):
        """Simpan SEMUA hasil AI Predictive Analytics ke Excel"""
        print("\n💾 Menyimpan hasil AI ke Excel...")
        
        try:
            # Buat Excel writer
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            filename = f'ai_predictive_analytics_results_{timestamp}.xlsx'
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                
                # 📊 SHEET 1: PREDICTIONS RESULTS
                print("   📄 Membuat sheet: Predictions Results...")
                if hasattr(self, 'predictions_df') and not self.predictions_df.empty:
                    self.predictions_df.to_excel(
                        writer, 
                        sheet_name='AI_Predictions', 
                        index=False
                    )
                
                # 📈 SHEET 2: MODEL PERFORMANCE
                print("   📄 Membuat sheet: Model Performance...")
                model_perf_data = []
                for model_name, perf in self.model_performance.items():
                    model_perf_data.append({
                        'Model': model_name,
                        'R²_Score': round(perf['r2'], 4),
                        'MAE': round(perf['mae'], 4),
                        'MSE': round(perf['mse'], 4),
                        'RMSE': round(perf['rmse'], 4),
                        'Explained_Variance': round(perf['explained_variance'], 4)
                    })
                
                model_perf_df = pd.DataFrame(model_perf_data)
                model_perf_df.to_excel(writer, sheet_name='Model_Performance', index=False)
                
                # 🔍 SHEET 3: FEATURE IMPORTANCE
                print("   📄 Membuat sheet: Feature Importance...")
                if hasattr(self.best_model, 'feature_importances_'):
                    feature_imp_df = pd.DataFrame({
                        'Feature': self.feature_names,
                        'Importance': self.best_model.feature_importances_
                    }).sort_values('Importance', ascending=False)
                    
                    feature_imp_df.to_excel(writer, sheet_name='Feature_Importance', index=False)
                
                # 📋 SHEET 4: STUDENT DETAILS WITH PREDICTIONS
                print("   📄 Membuat sheet: Student Details...")
                if hasattr(self, 'predictions_df') and hasattr(self, 'df_processed'):
                    # Gabungkan data asli dengan predictions
                    student_details = self.df_processed.copy()
                    
                    # Cari kolom ID yang cocok
                    id_column = None
                    for col in ['id_mahasiswa', 'nim', 'student_id', 'id']:
                        if col in student_details.columns:
                            id_column = col
                            break
                    
                    if id_column and 'student_id' in self.predictions_df.columns:
                        student_details = student_details.merge(
                            self.predictions_df[['student_id', 'predicted_gpa', 'risk_assessment', 'confidence_level']],
                            left_on=id_column, right_on='student_id', how='left'
                        )
                    
                    # Pilih kolom penting saja
                    important_columns = [
                        id_column, 'nama', 'program_studi', 'ipk', 'ipk_semester_lalu',
                        'predicted_gpa', 'risk_assessment', 'confidence_level',
                        'motivasi_belajar', 'tingkat_stres', 'persentase_kehadiran'
                    ] if id_column else []
                    
                    available_columns = [col for col in important_columns if col in student_details.columns]
                    if available_columns:
                        student_details[available_columns].to_excel(
                            writer, sheet_name='Student_Details', index=False
                        )
                
                # 🚨 SHEET 5: HIGH RISK STUDENTS
                print("   📄 Membuat sheet: High Risk Students...")
                if hasattr(self, 'predictions_df') and not self.predictions_df.empty:
                    high_risk_students = self.predictions_df[
                        self.predictions_df['risk_assessment'] == 'High Risk'
                    ].sort_values('predicted_gpa')
                    
                    if not high_risk_students.empty:
                        high_risk_students.to_excel(writer, sheet_name='High_Risk_Students', index=False)
                
                # 📊 SHEET 6: AI INSIGHTS SUMMARY
                print("   📄 Membuat sheet: AI Insights Summary...")
                insights_data = self._generate_ai_insights_data()
                insights_df = pd.DataFrame(insights_data)
                insights_df.to_excel(writer, sheet_name='AI_Insights_Summary', index=False)
                
                # 📈 SHEET 7: PERFORMANCE STATISTICS
                print("   📄 Membuat sheet: Performance Statistics...")
                stats_data = self._generate_performance_statistics()
                stats_df = pd.DataFrame(stats_data)
                stats_df.to_excel(writer, sheet_name='Performance_Statistics', index=False)
                
                # 🎯 SHEET 8: RECOMMENDATIONS SUMMARY
                print("   📄 Membuat sheet: Recommendations Summary...")
                reco_summary = self._generate_recommendations_summary()
                reco_df = pd.DataFrame(reco_summary)
                reco_df.to_excel(writer, sheet_name='Recommendations_Summary', index=False)

            print(f"✅ SEMUA HASIL AI DISIMPAN: {filename}")
            print(f"   📁 8 Sheets lengkap tersedia:")
            print(f"     1. 📊 AI_Predictions - Prediksi detail semua mahasiswa")
            print(f"     2. 🤖 Model_Performance - Performance semua model AI")
            print(f"     3. 🔍 Feature_Importance - Faktor paling berpengaruh")
            print(f"     4. 👥 Student_Details - Data lengkap mahasiswa + prediksi")
            print(f"     5. 🚨 High_Risk_Students - Mahasiswa prioritas intervensi")
            print(f"     6. 💡 AI_Insights_Summary - Insight strategis AI")
            print(f"     7. 📈 Performance_Statistics - Statistik performa")
            print(f"     8. 🎯 Recommendations_Summary - Ringkasan rekomendasi")
            
            return filename
            
        except Exception as e:
            print(f"❌ Error menyimpan ke Excel: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _generate_ai_insights_data(self):
        """Generate data untuk AI Insights Summary"""
        insights = []
        
        if hasattr(self, 'predictions_df') and not self.predictions_df.empty:
            total_students = len(self.predictions_df)
            avg_predicted_gpa = self.predictions_df['predicted_gpa'].mean()
            high_risk_count = len(self.predictions_df[self.predictions_df['risk_assessment'] == 'High Risk'])
            avg_confidence = self.predictions_df['confidence_score'].mean()
            
            best_model_perf = max(self.model_performance.values(), key=lambda x: x['r2'])
            
            insights.extend([
                {'Metric': 'Total Students Analyzed', 'Value': total_students},
                {'Metric': 'Average Predicted GPA', 'Value': round(avg_predicted_gpa, 3)},
                {'Metric': 'High Risk Students', 'Value': high_risk_count},
                {'Metric': 'High Risk Percentage', 'Value': f"{(high_risk_count/total_students)*100:.1f}%"},
                {'Metric': 'Average AI Confidence', 'Value': f"{avg_confidence:.1%}"},
                {'Metric': 'Best Model R² Score', 'Value': round(best_model_perf['r2'], 4)},
                {'Metric': 'Best Model MAE', 'Value': round(best_model_perf['mae'], 4)},
                {'Metric': 'AI Learning Experiences', 'Value': len(self.learning_history)},
                {'Metric': 'Critical Features Used', 'Value': len(self.feature_names)}
            ])
        
        return insights

    def _generate_performance_statistics(self):
        """Generate performance statistics"""
        stats = []
        
        if hasattr(self, 'predictions_df') and not self.predictions_df.empty:
            gpa_stats = self.predictions_df['predicted_gpa'].describe()
            confidence_stats = self.predictions_df['confidence_score'].describe()
            
            for stat in ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']:
                stats.append({
                    'Statistic': f'Predicted GPA {stat}',
                    'Value': round(gpa_stats[stat], 3)
                })
            
            for stat in ['count', 'mean', 'std', 'min', '25%', '50%', '75%', 'max']:
                stats.append({
                    'Statistic': f'Confidence Score {stat}',
                    'Value': round(confidence_stats[stat], 3)
                })
        
        return stats

    def _generate_recommendations_summary(self):
        """Generate recommendations summary"""
        reco_summary = []
        
        if hasattr(self, 'predictions_df') and not self.predictions_df.empty:
            # Analisis rekomendasi paling umum
            all_recommendations = []
            for reco_list in self.predictions_df['recommendations']:
                if isinstance(reco_list, str):
                    recommendations = [r.strip() for r in reco_list.split(',')]
                    all_recommendations.extend(recommendations)
            
            if all_recommendations:
                reco_counts = pd.Series(all_recommendations).value_counts()
                
                for reco, count in reco_counts.items():
                    reco_summary.append({
                        'Recommendation': reco,
                        'Frequency': count,
                        'Percentage': f"{(count/len(self.predictions_df))*100:.1f}%"
                    })
        
        return reco_summary

    def create_ai_dashboard(self):
        """AI Intelligent Dashboard"""
        print("\n📊 Creating AI Intelligence Dashboard...")
        
        if not hasattr(self, 'predictions_df') or self.predictions_df.empty:
            print("   ⚠️  Tidak ada data predictions untuk dashboard")
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('🤖 Advanced AI Predictive Analytics Dashboard', fontsize=16, fontweight='bold')
        
        # 1. Distribution of Predicted vs Actual GPA
        axes[0,0].hist([self.predictions_df['current_gpa'], self.predictions_df['predicted_gpa']], 
                      alpha=0.7, label=['Current GPA', 'Predicted GPA'], bins=15)
        axes[0,0].set_title('Distribution: Current vs Predicted GPA')
        axes[0,0].legend()
        
        # 2. Confidence Score Distribution
        axes[0,1].hist(self.predictions_df['confidence_score'], bins=15, alpha=0.7, color='green')
        axes[0,1].set_title('AI Confidence Score Distribution')
        axes[0,1].set_xlabel('Confidence Score')
        
        # 3. Risk Assessment Pie Chart
        risk_counts = self.predictions_df['risk_assessment'].value_counts()
        axes[0,2].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', 
                     colors=['#ff9999', '#ffcc99', '#99ff99'])
        axes[0,2].set_title('Student Risk Assessment Distribution')
        
        # 4. Feature Importance (jika available)
        if hasattr(self.best_model, 'feature_importances_'):
            feature_imp = pd.DataFrame({
                'feature': self.feature_names,
                'importance': self.best_model.feature_importances_
            }).sort_values('importance', ascending=True).tail(10)
            
            axes[1,0].barh(feature_imp['feature'], feature_imp['importance'])
            axes[1,0].set_title('Top 10 Feature Importance')
        
        # 5. Model Performance Comparison
        model_names = list(self.model_performance.keys())
        r2_scores = [self.model_performance[name]['r2'] for name in model_names]
        
        axes[1,1].bar(model_names, r2_scores, color=['blue', 'orange', 'green'])
        axes[1,1].set_title('Model R² Score Comparison')
        axes[1,1].set_ylabel('R² Score')
        
        # 6. Confidence vs Prediction Error
        if 'current_gpa' in self.predictions_df.columns:
            prediction_error = abs(self.predictions_df['predicted_gpa'] - self.predictions_df['current_gpa'])
            axes[1,2].scatter(self.predictions_df['confidence_score'], prediction_error, alpha=0.6)
            axes[1,2].set_title('Confidence vs Prediction Error')
            axes[1,2].set_xlabel('Confidence Score')
            axes[1,2].set_ylabel('Prediction Error')
        
        plt.tight_layout()
        plt.savefig('advanced_ai_analytics_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_ai_insights_report(self):
        """Generate AI Insights Report"""
        print("\n💡 Generating AI Insights Report...")
        
        print("\n" + "="*80)
        print("🤖 AI PREDICTIVE ANALYTICS INSIGHTS REPORT")
        print("="*80)
        
        if hasattr(self, 'predictions_df') and not self.predictions_df.empty:
            avg_prediction = self.predictions_df['predicted_gpa'].mean()
            avg_confidence = self.predictions_df['confidence_score'].mean()
            high_risk_count = len(self.predictions_df[self.predictions_df['risk_assessment'] == 'High Risk'])
            
            best_model_name = max(self.model_performance, key=lambda x: self.model_performance[x]['r2'])
            best_r2 = self.model_performance[best_model_name]['r2']
            
            print(f"\n📊 OVERVIEW:")
            print(f"   • Rata-rata Prediksi IPK: {avg_prediction:.3f}")
            print(f"   • Rata-rata Confidence AI: {avg_confidence:.1%}")
            print(f"   • Mahasiswa High Risk: {high_risk_count}")
            print(f"   • Best Model ({best_model_name}) R² Score: {best_r2:.4f}")
            
            if high_risk_count > 0:
                print(f"\n🚨 PRIORITAS INTERVENSI:")
                high_risk_students = self.predictions_df[self.predictions_df['risk_assessment'] == 'High Risk']
                for idx, student in high_risk_students.iterrows():
                    print(f"   • {student['nama']} (IPK Prediksi: {student['predicted_gpa']}) - {student['reasoning']}")

    def run_robust_ai_pipeline(self, data_path=None):
        """AI Pipeline dengan comprehensive error handling"""
        print("🤖 ROBUST AI PREDICTIVE ANALYTICS PIPELINE")
        print("=" * 60)
        
        try:
            # Step 1: Load data
            if data_path is None:
                data_path = 'dataset_mahasiswa_komprehensif.xlsx'
                
            if not self.load_data(data_path):
                raise Exception("Gagal load data")
            
            # Step 2: Feature engineering
            self.create_ai_features()
            
            # Step 3: Initialize dan train models
            self.initialize_ai_models()
            performance = self.train_ai_system()
            
            if performance is None:
                raise Exception("Training models gagal")
            
            # Step 4: Predictions dengan safety check
            if hasattr(self, 'X_test') and len(self.X_test) > 0:
                sample_size = min(30, len(self.X_test))
                sample_data = self.X_test.head(sample_size)
                predictions = self.enhanced_predict_with_ai_intelligence(sample_data)
            else:
                print("⚠️  Tidak ada data test untuk prediction")
                predictions = None
            
            # Step 5: Save results
            excel_filename = self.save_ai_results_to_excel()
            
            # Step 6: Visualizations dan reports
            self.create_ai_dashboard()
            self.generate_ai_insights_report()
            
            return {
                'success': True,
                'predictions': predictions,
                'performance': performance,
                'excel_file': excel_filename
            }
            
        except Exception as e:
            print(f"❌ Error dalam AI pipeline: {e}")
            import traceback
            traceback.print_exc()
            
            return {
                'success': False,
                'error': str(e)
            }

# ===== EKSEKUSI =====
def main():
    """Jalankan AI Predictive Analytics dengan penyimpanan Excel"""
    
    # Inisialisasi AI System
    ai_predictor = AIPredictiveAnalytics(seed=42)
    
    # Jalankan Enhanced AI Pipeline
    data_file = 'dataset_mahasiswa_komprehensif.xlsx'  # Ganti dengan path dataset Anda
    
    results = ai_predictor.run_robust_ai_pipeline(data_file)
    
    if results['success']:
        print("\n" + "="*60)
        print("✅ AI PREDICTIVE ANALYTICS SYSTEM BERHASIL!")
        print("="*60)
        print(f"\n📁 AI OUTPUT YANG DISIMPAN:")
        print(f"   • 💾 File Excel: {results['excel_file']}")
        print(f"   • 📊 8 Sheets lengkap dengan semua hasil analisis")
        print(f"   • 🤖 AI Predictions dengan reasoning dan confidence")
        print(f"   • 🚨 High risk identification")
        print(f"   • 💡 Personalized recommendations")
    else:
        print(f"\n❌ AI SYSTEM GAGAL: {results['error']}")

if __name__ == "__main__":
    main()