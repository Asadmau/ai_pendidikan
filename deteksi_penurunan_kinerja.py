import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, silhouette_score
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class EarlyWarningSystem:
    """
    Sistem Deteksi Dini Penurunan Kinerja Mahasiswa
    """
    
    def __init__(self, seed=42):
        self.seed = seed
        self.scaler = StandardScaler()
        self.results = {}
        
    def load_data(self, file_path):
        """Load dataset mahasiswa"""
        print("📁 Memuat dataset...")
        try:
            self.df = pd.read_excel(file_path)
            print(f"✅ Dataset loaded: {self.df.shape[0]} records, {self.df.shape[1]} features")
            return True
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return False
    
    def calculate_decline_metrics(self):
        """Hitung metrics penurunan kinerja"""
        print("\n📉 Menghitung metrics penurunan kinerja...")
        
        df_processed = self.df.copy()
        
        # 1. Hitung penurunan performa
        df_processed['penurunan_ipk'] = df_processed['ipk_semester_lalu'] - df_processed['ipk']
        df_processed['penurunan_kehadiran'] = df_processed['kehadiran_semester_lalu'] - df_processed['persentase_kehadiran']
        df_processed['penurunan_nilai'] = df_processed['nilai_tugas_semester_lalu'] - df_processed['rata_rata_nilai_tugas']
        
        # 2. Persentase penurunan
        df_processed['pct_penurunan_ipk'] = (df_processed['penurunan_ipk'] / df_processed['ipk_semester_lalu']) * 100
        df_processed['pct_penurunan_kehadiran'] = (df_processed['penurunan_kehadiran'] / df_processed['kehadiran_semester_lalu']) * 100
        
        # 3. Risk flags
        df_processed['flag_ipk_turun'] = (df_processed['penurunan_ipk'] > 0.3).astype(int)
        df_processed['flag_kehadiran_turun'] = (df_processed['penurunan_kehadiran'] > 10).astype(int)
        df_processed['flag_nilai_turun'] = (df_processed['penurunan_nilai'] > 10).astype(int)
        df_processed['flag_ipk_rendah'] = (df_processed['ipk'] < 2.5).astype(int)
        df_processed['flag_kehadiran_rendah'] = (df_processed['persentase_kehadiran'] < 70).astype(int)
        
        # 4. Total flags
        df_processed['total_flags'] = (df_processed['flag_ipk_turun'] + 
                                     df_processed['flag_kehadiran_turun'] + 
                                     df_processed['flag_nilai_turun'] + 
                                     df_processed['flag_ipk_rendah'] + 
                                     df_processed['flag_kehadiran_rendah'])
        
        # 5. Composite Risk Score
        df_processed['risk_score'] = (
            (df_processed['penurunan_ipk'].clip(lower=0) * 2) +           # Weighted decline
            (df_processed['penurunan_kehadiran'].clip(lower=0) * 0.1) +   # Attendance decline
            ((3.0 - df_processed['ipk']).clip(lower=0) * 0.5) +           # Low GPA penalty
            ((100 - df_processed['persentase_kehadiran']).clip(lower=0) * 0.05) +  # Low attendance
            (df_processed['tingkat_stres'] * 0.1) +                       # Stress factor
            ((10 - df_processed['motivasi_belajar']) * 0.2) +             # Low motivation
            (df_processed['jumlah_mata_kuliah_ulang'] * 0.3)              # Repeat courses
        )
        
        # 6. Academic Health Index
        df_processed['academic_health'] = (
            (df_processed['ipk'] / 4.0) * 0.25 +
            (df_processed['persentase_kehadiran'] / 100) * 0.20 +
            (df_processed['motivasi_belajar'] / 10) * 0.15 +
            ((10 - df_processed['tingkat_stres']) / 10) * 0.15 +
            (df_processed['manajemen_waktu'] / 10) * 0.10 +
            (df_processed['frekuensi_konsultasi_dosen'] / 12) * 0.10 +
            (1 - (df_processed['jumlah_mata_kuliah_ulang'] / 5)) * 0.05
        )
        
        # 7. Decline Severity Classification
        conditions = [
            (df_processed['risk_score'] < 2) & (df_processed['total_flags'] == 0),
            (df_processed['risk_score'] < 5) & (df_processed['total_flags'] <= 2),
            (df_processed['risk_score'] < 8) & (df_processed['total_flags'] <= 4),
            (df_processed['risk_score'] >= 8) | (df_processed['total_flags'] >= 3)
        ]
        choices = ['Rendah', 'Sedang', 'Tinggi', 'Kritis']
        df_processed['risk_level'] = np.select(conditions, choices, default='Sedang')
        
        self.df_processed = df_processed
        print("✅ Metrics penurunan kinerja berhasil dihitung")
        
    def anomaly_detection(self):
        """Deteksi anomaly menggunakan Isolation Forest"""
        print("\n🔍 Melakukan anomaly detection...")
        
        # Features untuk anomaly detection
        anomaly_features = [
            'ipk', 'persentase_kehadiran', 'motivasi_belajar', 
            'tingkat_stres', 'risk_score', 'academic_health',
            'penurunan_ipk', 'penurunan_kehadiran'
        ]
        
        available_features = [f for f in anomaly_features if f in self.df_processed.columns]
        X_anomaly = self.df_processed[available_features].fillna(0)
        
        # Standardisasi
        X_scaled = self.scaler.fit_transform(X_anomaly)
        
        # Isolation Forest
        iso_forest = IsolationForest(
            contamination=0.15,  # 15% dianggap anomaly
            random_state=self.seed,
            n_estimators=100
        )
        
        anomalies = iso_forest.fit_predict(X_scaled)
        anomaly_scores = iso_forest.decision_function(X_scaled)
        
        self.df_processed['is_anomaly'] = anomalies
        self.df_processed['anomaly_score'] = anomaly_scores
        self.df_processed['is_high_risk'] = (anomalies == -1).astype(int)
        
        print(f"📊 Anomaly Detection Results:")
        print(f"   • Normal: {(anomalies == 1).sum()}")
        print(f"   • Anomaly/High Risk: {(anomalies == -1).sum()}")
        print(f"   • High Risk Rate: {(anomalies == -1).mean():.1%}")
        
        self.anomaly_model = iso_forest
        
    def student_clustering(self):
        """Clustering mahasiswa berdasarkan pola kinerja"""
        print("\n🎯 Melakukan clustering mahasiswa...")
        
        clustering_features = [
            'ipk', 'persentase_kehadiran', 'motivasi_belajar',
            'tingkat_stres', 'academic_health', 'risk_score',
            'frekuensi_konsultasi_dosen', 'penggunaan_platform_online'
        ]
        
        available_features = [f for f in clustering_features if f in self.df_processed.columns]
        X_cluster = self.df_processed[available_features].fillna(0)
        
        # Standardisasi
        X_cluster_scaled = self.scaler.fit_transform(X_cluster)
        
        # Optimal number of clusters menggunakan silhouette score
        best_score = -1
        best_k = 4
        
        for k in range(3, 7):
            kmeans = KMeans(n_clusters=k, random_state=self.seed, n_init=10)
            cluster_labels = kmeans.fit_predict(X_cluster_scaled)
            score = silhouette_score(X_cluster_scaled, cluster_labels)
            
            if score > best_score:
                best_score = score
                best_k = k
                best_kmeans = kmeans
        
        # Final clustering dengan k terbaik
        final_clusters = best_kmeans.fit_predict(X_cluster_scaled)
        self.df_processed['cluster'] = final_clusters
        
        # Beri label cluster berdasarkan karakteristik
        cluster_profiles = self.df_processed.groupby('cluster').agg({
            'ipk': 'mean',
            'persentase_kehadiran': 'mean',
            'risk_score': 'mean',
            'academic_health': 'mean',
            'is_high_risk': 'mean'
        }).round(3)
        
        # Assign meaningful labels
        cluster_labels = {}
        for cluster_id in range(best_k):
            ipk_mean = cluster_profiles.loc[cluster_id, 'ipk']
            risk_mean = cluster_profiles.loc[cluster_id, 'risk_score']
            health_mean = cluster_profiles.loc[cluster_id, 'academic_health']
            
            if ipk_mean > 3.5 and risk_mean < 2:
                cluster_labels[cluster_id] = 'High Achiever'
            elif ipk_mean > 3.0 and risk_mean < 4:
                cluster_labels[cluster_id] = 'Stable Performer'
            elif ipk_mean > 2.5 and risk_mean < 6:
                cluster_labels[cluster_id] = 'Moderate Risk'
            elif health_mean > 0.6:
                cluster_labels[cluster_id] = 'At Risk - Good Potential'
            else:
                cluster_labels[cluster_id] = 'Critical Risk'
        
        self.df_processed['cluster_label'] = self.df_processed['cluster'].map(cluster_labels)
        
        print(f"📈 Clustering Results (k={best_k}, silhouette={best_score:.3f}):")
        for cluster_id, label in cluster_labels.items():
            count = (self.df_processed['cluster'] == cluster_id).sum()
            risk_rate = self.df_processed[self.df_processed['cluster'] == cluster_id]['is_high_risk'].mean()
            print(f"   • Cluster {cluster_id} ({label}): {count} students ({risk_rate:.1%} high risk)")
        
        self.cluster_model = best_kmeans
        
    def identify_high_risk_students(self):
        """Identifikasi mahasiswa berisiko tinggi"""
        print("\n🚨 Mengidentifikasi mahasiswa berisiko tinggi...")
        
        # Kriteria high risk
        high_risk_criteria = (
            (self.df_processed['is_high_risk'] == 1) |
            (self.df_processed['risk_level'] == 'Kritis') |
            (self.df_processed['total_flags'] >= 3) |
            (self.df_processed['cluster_label'].isin(['Critical Risk', 'At Risk - Good Potential']))
        )
        
        self.df_processed['high_risk_student'] = high_risk_criteria.astype(int)
        
        # Priority score untuk intervensi
        self.df_processed['intervention_priority'] = (
            (self.df_processed['risk_score'] / self.df_processed['risk_score'].max()) * 0.4 +
            (self.df_processed['total_flags'] / 5) * 0.3 +
            (1 - self.df_processed['academic_health']) * 0.2 +
            (self.df_processed['anomaly_score'].clip(upper=0) / self.df_processed['anomaly_score'].min()) * 0.1
        )
        
        high_risk_count = self.df_processed['high_risk_student'].sum()
        total_students = len(self.df_processed)
        
        print(f"📊 High Risk Identification:")
        print(f"   • Total Students: {total_students}")
        print(f"   • High Risk Students: {high_risk_count} ({high_risk_count/total_students:.1%})")
        print(f"   • Risk Level Distribution:")
        print(self.df_processed['risk_level'].value_counts().sort_index())
        
    def generate_intervention_recommendations(self):
        """Generate rekomendasi intervensi berdasarkan risk profile"""
        print("\n💡 Generate rekomendasi intervensi...")
        
        high_risk_df = self.df_processed[self.df_processed['high_risk_student'] == 1]
        
        recommendations = []
        
        for risk_level in ['Kritis', 'Tinggi', 'Sedang']:
            students = high_risk_df[high_risk_df['risk_level'] == risk_level]
            
            if len(students) > 0:
                # Analisis pola masalah
                ipk_issue = (students['ipk'] < 2.5).mean()
                attendance_issue = (students['persentase_kehadiran'] < 70).mean()
                motivation_issue = (students['motivasi_belajar'] < 5).mean()
                stress_issue = (students['tingkat_stres'] > 7).mean()
                decline_issue = (students['penurunan_ipk'] > 0.3).mean()
                
                # Generate rekomendasi berdasarkan pola
                if risk_level == 'Kritis':
                    intervention = "INTERVENSI INTENSIF: Konseling mendalam + Monitoring harian + Program tutoring intensif"
                    timeframe = "SEGERA"
                elif risk_level == 'Tinggi':
                    intervention = "INTERVENSI AKTIF: Konseling mingguan + Academic advising + Program tutoring"
                    timeframe = "1 MINGGU"
                else:
                    intervention = "INTERVENSI PREVENTIF: Academic advising + Monitoring bulanan + Workshop motivasi"
                    timeframe = "2 MINGGU"
                
                recommendations.append({
                    'Risk_Level': risk_level,
                    'Jumlah_Mahasiswa': len(students),
                    'Intervensi': intervention,
                    'Timeframe': timeframe,
                    'IPK_Issue_Rate': f"{ipk_issue:.1%}",
                    'Attendance_Issue_Rate': f"{attendance_issue:.1%}",
                    'Motivation_Issue_Rate': f"{motivation_issue:.1%}",
                    'Stress_Issue_Rate': f"{stress_issue:.1%}",
                    'Decline_Issue_Rate': f"{decline_issue:.1%}"
                })
        
        self.recommendations_df = pd.DataFrame(recommendations)
        return self.recommendations_df
    
    def create_visualizations(self):
        """Buat visualisasi untuk hasil deteksi"""
        print("\n📈 Membuat visualisasi...")
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('SISTEM DETEKSI DINI PENURUNAN KINERJA MAHASISWA', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # 1. Risk Level Distribution
        risk_counts = self.df_processed['risk_level'].value_counts()
        colors = ['green', 'yellow', 'orange', 'red']
        axes[0, 0].pie(risk_counts.values, labels=risk_counts.index, autopct='%1.1f%%', 
                      colors=colors, startangle=90)
        axes[0, 0].set_title('Distribusi Level Risiko', fontweight='bold')
        
        # 2. Risk Score vs Academic Health
        scatter = axes[0, 1].scatter(self.df_processed['risk_score'], 
                                   self.df_processed['academic_health'],
                                   c=self.df_processed['high_risk_student'], 
                                   cmap='coolwarm', alpha=0.6, s=50)
        axes[0, 1].set_xlabel('Risk Score')
        axes[0, 1].set_ylabel('Academic Health Index')
        axes[0, 1].set_title('Risk Score vs Academic Health', fontweight='bold')
        axes[0, 1].axhline(y=0.6, color='red', linestyle='--', alpha=0.5, label='Health Threshold')
        axes[0, 1].axvline(x=5, color='orange', linestyle='--', alpha=0.5, label='Risk Threshold')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Cluster Analysis
        cluster_analysis = self.df_processed.groupby('cluster_label').agg({
            'ipk': 'mean',
            'persentase_kehadiran': 'mean',
            'high_risk_student': 'mean'
        })
        
        x_pos = np.arange(len(cluster_analysis))
        width = 0.25
        
        axes[0, 2].bar(x_pos - width, cluster_analysis['ipk'], width, label='IPK', alpha=0.8)
        axes[0, 2].bar(x_pos, cluster_analysis['persentase_kehadiran']/100, width, label='Kehadiran', alpha=0.8)
        axes[0, 2].bar(x_pos + width, cluster_analysis['high_risk_student'], width, label='High Risk Rate', alpha=0.8)
        
        axes[0, 2].set_xlabel('Cluster')
        axes[0, 2].set_ylabel('Score/Rate')
        axes[0, 2].set_title('Cluster Performance Analysis', fontweight='bold')
        axes[0, 2].set_xticks(x_pos)
        axes[0, 2].set_xticklabels(cluster_analysis.index, rotation=45)
        axes[0, 2].legend()
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. Decline Patterns
        decline_features = ['penurunan_ipk', 'penurunan_kehadiran', 'penurunan_nilai']
        decline_data = self.df_processed[decline_features].mean()
        
        axes[1, 0].bar(decline_data.index, decline_data.values, color=['red', 'blue', 'green'])
        axes[1, 0].set_title('Rata-rata Penurunan Performa', fontweight='bold')
        axes[1, 0].set_ylabel('Besaran Penurunan')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. High Risk Students by Program Studi
        if 'program_studi' in self.df_processed.columns:
            risk_by_prodi = self.df_processed.groupby('program_studi')['high_risk_student'].mean().sort_values(ascending=False)
            axes[1, 1].barh(range(len(risk_by_prodi.head(10))), risk_by_prodi.head(10).values)
            axes[1, 1].set_yticks(range(len(risk_by_prodi.head(10))))
            axes[1, 1].set_yticklabels(risk_by_prodi.head(10).index)
            axes[1, 1].set_title('Top 10 Program Studi dengan Risk Tertinggi', fontweight='bold')
            axes[1, 1].set_xlabel('Persentase Mahasiswa Berisiko')
            axes[1, 1].grid(True, alpha=0.3)
        
        # 6. Intervention Priority Distribution
        priority_bins = pd.cut(self.df_processed['intervention_priority'], bins=5, labels=['Sangat Rendah', 'Rendah', 'Sedang', 'Tinggi', 'Sangat Tinggi'])
        priority_counts = priority_bins.value_counts()
        axes[1, 2].bar(priority_counts.index, priority_counts.values, color='purple', alpha=0.7)
        axes[1, 2].set_title('Distribusi Prioritas Intervensi', fontweight='bold')
        axes[1, 2].set_ylabel('Jumlah Mahasiswa')
        axes[1, 2].tick_params(axis='x', rotation=45)
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('deteksi_penurunan_kinerja.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_early_warning_report(self):
        """Generate laporan early warning comprehensive"""
        print("\n📋 Generate laporan early warning...")
        
        high_risk_students = self.df_processed[self.df_processed['high_risk_student'] == 1]
        
        # Top 10 mahasiswa dengan prioritas tertinggi
        top_priority = high_risk_students.nlargest(10, 'intervention_priority')[
            ['id_mahasiswa', 'nama', 'program_studi', 'ipk', 'persentase_kehadiran', 
             'risk_level', 'intervention_priority', 'total_flags', 'cluster_label']
        ]
        
        # Statistik utama
        total_students = len(self.df_processed)
        high_risk_count = len(high_risk_students)
        critical_risk = len(high_risk_students[high_risk_students['risk_level'] == 'Kritis'])
        
        # Trend analysis
        avg_ipk_decline = self.df_processed['penurunan_ipk'].mean()
        avg_attendance_decline = self.df_processed['penurunan_kehadiran'].mean()
        
        print("\n" + "="*70)
        print("🚨 LAPORAN DETEKSI DINI PENURUNAN KINERJA MAHASISWA")
        print("="*70)
        
        print(f"\n📊 OVERVIEW:")
        print(f"   • Total Mahasiswa: {total_students}")
        print(f"   • Berisiko Tinggi: {high_risk_count} ({high_risk_count/total_students:.1%})")
        print(f"   • Risiko Kritis: {critical_risk}")
        print(f"   • Rata-rata Penurunan IPK: {avg_ipk_decline:.3f}")
        print(f"   • Rata-rata Penurunan Kehadiran: {avg_attendance_decline:.1f}%")
        
        print(f"\n🎯 TOP 10 PRIORITAS INTERVENSI:")
        print(top_priority.to_string(index=False))
        
        print(f"\n🔍 POLA PENURUNAN:")
        decline_analysis = self.df_processed.groupby('cluster_label').agg({
            'ipk': 'mean',
            'persentase_kehadiran': 'mean',
            'risk_score': 'mean',
            'high_risk_student': 'sum'
        }).round(3)
        print(decline_analysis)
        
        return top_priority
    
    def save_results(self):
        """Simpan semua hasil analisis"""
        print("\n💾 Menyimpan hasil analisis...")
        
        with pd.ExcelWriter('hasil_deteksi_penurunan_kinerja.xlsx', engine='openpyxl') as writer:
            
            # Sheet 1: Data lengkap dengan hasil deteksi
            self.df_processed.to_excel(writer, sheet_name='Data_Mahasiswa_Deteksi', index=False)
            
            # Sheet 2: Mahasiswa berisiko tinggi
            high_risk_students = self.df_processed[self.df_processed['high_risk_student'] == 1]
            high_risk_students.to_excel(writer, sheet_name='Mahasiswa_Berisiko_Tinggi', index=False)
            
            # Sheet 3: Rekomendasi Intervensi
            if hasattr(self, 'recommendations_df'):
                self.recommendations_df.to_excel(writer, sheet_name='Rekomendasi_Intervensi', index=False)
            
            # Sheet 4: Early Warning Report
            early_warning_report = self.generate_early_warning_report()
            early_warning_report.to_excel(writer, sheet_name='Early_Warning_Report', index=False)
            
            # Sheet 5: Cluster Analysis
            cluster_summary = self.df_processed.groupby('cluster_label').agg({
                'id_mahasiswa': 'count',
                'ipk': ['mean', 'std'],
                'persentase_kehadiran': ['mean', 'std'],
                'risk_score': 'mean',
                'high_risk_student': 'sum'
            }).round(3)
            cluster_summary.to_excel(writer, sheet_name='Cluster_Analysis')
            
            # Sheet 6: Risk Analysis
            risk_analysis = pd.crosstab(self.df_processed['risk_level'], 
                                      self.df_processed['high_risk_student'], 
                                      normalize='index')
            risk_analysis['Total_Mahasiswa'] = self.df_processed['risk_level'].value_counts()
            risk_analysis.to_excel(writer, sheet_name='Risk_Analysis')
        
        print("✅ Hasil analisis disimpan ke 'hasil_deteksi_penurunan_kinerja.xlsx'")
    
    def run_pipeline(self, data_path):
        """Jalankan seluruh pipeline deteksi dini"""
        print("🚨 MEMULAI SISTEM DETEKSI DINI PENURUNAN KINERJA")
        print("=" * 60)
        
        # Step 1: Load data
        if not self.load_data(data_path):
            return
        
        # Step 2: Calculate decline metrics
        self.calculate_decline_metrics()
        
        # Step 3: Anomaly detection
        self.anomaly_detection()
        
        # Step 4: Student clustering
        self.student_clustering()
        
        # Step 5: Identify high risk students
        self.identify_high_risk_students()
        
        # Step 6: Generate recommendations
        recommendations = self.generate_intervention_recommendations()
        print("\n📋 REKOMENDASI INTERVENSI:")
        print(recommendations.to_string(index=False))
        
        # Step 7: Create visualizations
        self.create_visualizations()
        
        # Step 8: Generate report
        self.generate_early_warning_report()
        
        # Step 9: Save results
        self.save_results()
        
        print("\n" + "="*60)
        print("✅ SISTEM DETEKSI DINI PENURUNAN KINERJA SELESAI!")
        print("="*60)
        print(f"\n📁 OUTPUT YANG DIHASILKAN:")
        print(f"   • 📊 deteksi_penurunan_kinerja.png - Visualisasi analisis")
        print(f"   • 📋 hasil_deteksi_penurunan_kinerja.xlsx - Laporan lengkap (6 sheets)")
        print(f"   • 🚨 {len(self.df_processed[self.df_processed['high_risk_student'] == 1])} mahasiswa teridentifikasi berisiko")
        print(f"   • 💡 {len(recommendations)} rekomendasi intervensi dihasilkan")

# ===== EKSEKUSI =====
def main():
    """Fungsi utama"""
    
    # Inisialisasi sistem early warning
    early_warning_system = EarlyWarningSystem(seed=42)
    
    # Jalankan pipeline
    data_file = 'dataset_mahasiswa_komprehensif.xlsx'  # Ganti dengan path file Anda
    early_warning_system.run_pipeline(data_file)

if __name__ == "__main__":
    main()