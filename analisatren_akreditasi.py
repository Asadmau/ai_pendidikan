import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

class AccreditationQualityAnalyzer:
    """
    Sistem Analisis Tren Akreditasi & Mutu Pendidikan
    """
    
    def __init__(self, seed=42):
        self.seed = seed
        self.scaler = StandardScaler()
        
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
    
    def calculate_accreditation_metrics(self):
        """Hitung metrics untuk analisis akreditasi"""
        print("\n📊 Menghitung metrics akreditasi...")
        
        df_processed = self.df.copy()
        
        # 1. Academic Performance Metrics
        df_processed['graduation_rate'] = np.where(
            df_processed['status_akademik'] == 'Lulus', 1, 0
        )
        
        df_processed['timely_graduation_rate'] = df_processed['tepat_waktu']
        
        # 2. Student Quality Indicators
        df_processed['academic_excellence'] = np.where(
            df_processed['ipk'] >= 3.5, 1, 0
        )
        
        df_processed['satisfactory_performance'] = np.where(
            df_processed['ipk'] >= 3.0, 1, 0
        )
        
        df_processed['at_risk_students'] = np.where(
            (df_processed['ipk'] < 2.5) | 
            (df_processed['persentase_kehadiran'] < 70), 1, 0
        )
        
        # 3. Learning Environment Quality
        df_processed['learning_engagement'] = (
            (df_processed['motivasi_belajar'] / 10) * 0.3 +
            (df_processed['frekuensi_konsultasi_dosen'] / 12) * 0.3 +
            (df_processed['penggunaan_platform_online'] / 10) * 0.2 +
            (df_processed['partisipasi_seminar'] / 10) * 0.2
        )
        
        df_processed['academic_support_quality'] = (
            (df_processed['frekuensi_konsultasi_dosen'] / 12) * 0.4 +
            (df_processed['penggunaan_platform_online'] / 10) * 0.3 +
            (df_processed['frekuensi_perpustakaan'] / 30) * 0.3
        )
        
        # 4. Program Quality Indicators
        df_processed['program_completion_rate'] = np.where(
            df_processed['jumlah_sks_lulus'] >= 144, 1, 0
        )
        
        df_processed['satisfactory_progress'] = np.where(
            df_processed['progress_sks'] >= 0.7, 1, 0
        )
        
        # 5. Faculty-Student Interaction
        df_processed['faculty_interaction_quality'] = (
            (df_processed['frekuensi_konsultasi_dosen'] / 12) * 0.6 +
            (df_processed['interaksi_sosial'] / 10) * 0.4
        )
        
        self.df_processed = df_processed
        print("✅ Metrics akreditasi berhasil dihitung")
        
    def analyze_program_performance(self):
        """Analisis performa per program studi"""
        print("\n🎯 Menganalisis performa program studi...")
        
        if 'program_studi' not in self.df_processed.columns:
            print("❌ Kolom 'program_studi' tidak ditemukan")
            return
        
        program_metrics = self.df_processed.groupby('program_studi').agg({
            'ipk': ['mean', 'std', 'count'],
            'graduation_rate': 'mean',
            'timely_graduation_rate': 'mean',
            'academic_excellence': 'mean',
            'at_risk_students': 'mean',
            'learning_engagement': 'mean',
            'academic_support_quality': 'mean',
            'program_completion_rate': 'mean',
            'satisfactory_progress': 'mean',
            'faculty_interaction_quality': 'mean'
        }).round(3)
        
        # Flatten column names
        program_metrics.columns = ['_'.join(col).strip() for col in program_metrics.columns.values]
        
        # Hitung overall program quality score
        program_metrics['overall_quality_score'] = (
            program_metrics['ipk_mean'] * 0.2 +
            program_metrics['graduation_rate_mean'] * 0.15 +
            program_metrics['timely_graduation_rate_mean'] * 0.15 +
            program_metrics['academic_excellence_mean'] * 0.1 +
            (1 - program_metrics['at_risk_students_mean']) * 0.1 +
            program_metrics['learning_engagement_mean'] * 0.1 +
            program_metrics['academic_support_quality_mean'] * 0.1 +
            program_metrics['program_completion_rate_mean'] * 0.05 +
            program_metrics['satisfactory_progress_mean'] * 0.05
        )
        
        # Klasifikasi kualitas program
        conditions = [
            program_metrics['overall_quality_score'] >= 0.8,
            program_metrics['overall_quality_score'] >= 0.6,
            program_metrics['overall_quality_score'] >= 0.4,
            program_metrics['overall_quality_score'] < 0.4
        ]
        choices = ['Sangat Baik', 'Baik', 'Cukup', 'Perlu Perbaikan']
        program_metrics['quality_category'] = np.select(conditions, choices, default='Cukup')
        
        self.program_metrics = program_metrics.sort_values('overall_quality_score', ascending=False)
        
        print("📈 Top 5 Program Studi Berdasarkan Kualitas:")
        for i, (program, row) in enumerate(self.program_metrics.head().iterrows(), 1):
            print(f"   {i}. {program}: {row['overall_quality_score']:.3f} ({row['quality_category']})")
        
        return self.program_metrics
    
    def analyze_trends_over_time(self):
        """Analisis tren berdasarkan tahun masuk"""
        print("\n📈 Menganalisis tren berdasarkan tahun...")
        
        if 'tahun_masuk' not in self.df_processed.columns:
            print("❌ Kolom 'tahun_masuk' tidak ditemukan")
            return
        
        yearly_metrics = self.df_processed.groupby('tahun_masuk').agg({
            'ipk': 'mean',
            'graduation_rate': 'mean',
            'timely_graduation_rate': 'mean',
            'academic_excellence': 'mean',
            'at_risk_students': 'mean',
            'learning_engagement': 'mean',
            'program_completion_rate': 'mean'
        }).round(3)
        
        # Hitung growth rates
        for metric in ['ipk', 'graduation_rate', 'timely_graduation_rate', 'academic_excellence']:
            yearly_metrics[f'{metric}_growth'] = yearly_metrics[metric].pct_change() * 100
        
        self.yearly_metrics = yearly_metrics
        
        print("📊 Tren Tahunan:")
        for year, metrics in yearly_metrics.iterrows():
            print(f"   Tahun {year}:")
            print(f"     • IPK: {metrics['ipk']:.2f}")
            print(f"     • Kelulusan: {metrics['graduation_rate']:.1%}")
            print(f"     • Tepat Waktu: {metrics['timely_graduation_rate']:.1%}")
        
        return self.yearly_metrics
    
    def perform_cluster_analysis(self):
        """Analisis clustering untuk segmentasi kualitas"""
        print("\n🔍 Melakukan analisis clustering...")
        
        clustering_features = [
            'ipk_mean', 'graduation_rate_mean', 'timely_graduation_rate_mean',
            'academic_excellence_mean', 'at_risk_students_mean',
            'learning_engagement_mean', 'academic_support_quality_mean'
        ]
        
        available_features = [f for f in clustering_features if f in self.program_metrics.columns]
        X_cluster = self.program_metrics[available_features].fillna(0)
        
        # Standardisasi
        X_cluster_scaled = self.scaler.fit_transform(X_cluster)
        
        # Cari jumlah cluster optimal
        best_score = -1
        best_k = 3
        
        for k in range(2, 6):
            kmeans = KMeans(n_clusters=k, random_state=self.seed, n_init=10)
            cluster_labels = kmeans.fit_predict(X_cluster_scaled)
            score = silhouette_score(X_cluster_scaled, cluster_labels)
            
            if score > best_score:
                best_score = score
                best_k = k
                best_kmeans = kmeans
        
        # Final clustering
        final_clusters = best_kmeans.fit_predict(X_cluster_scaled)
        self.program_metrics['quality_cluster'] = final_clusters
        
        # Beri label cluster
        cluster_profiles = self.program_metrics.groupby('quality_cluster').agg({
            'overall_quality_score': 'mean',
            'ipk_mean': 'mean',
            'graduation_rate_mean': 'mean',
            'at_risk_students_mean': 'mean'
        }).round(3)
        
        cluster_labels = {}
        for cluster_id in range(best_k):
            quality_score = cluster_profiles.loc[cluster_id, 'overall_quality_score']
            at_risk_rate = cluster_profiles.loc[cluster_id, 'at_risk_students_mean']
            
            if quality_score >= 0.7 and at_risk_rate <= 0.2:
                cluster_labels[cluster_id] = 'High Performance'
            elif quality_score >= 0.5 and at_risk_rate <= 0.4:
                cluster_labels[cluster_id] = 'Medium Performance'
            elif quality_score >= 0.3:
                cluster_labels[cluster_id] = 'Developing Performance'
            else:
                cluster_labels[cluster_id] = 'Needs Improvement'
        
        self.program_metrics['quality_cluster_label'] = self.program_metrics['quality_cluster'].map(cluster_labels)
        
        print(f"📊 Clustering Results (k={best_k}, silhouette={best_score:.3f}):")
        for cluster_id, label in cluster_labels.items():
            count = (self.program_metrics['quality_cluster'] == cluster_id).sum()
            avg_quality = self.program_metrics[self.program_metrics['quality_cluster'] == cluster_id]['overall_quality_score'].mean()
            print(f"   • Cluster {cluster_id} ({label}): {count} programs, avg score: {avg_quality:.3f}")
        
        self.cluster_model = best_kmeans
        
    def calculate_accreditation_scores(self):
        """Hitung skor akreditasi berdasarkan standar BAN-PT"""
        print("\n🎓 Menghitung skor akreditasi...")
        
        accreditation_scores = []
        
        for program, metrics in self.program_metrics.iterrows():
            # Standar 1: Visi, Misi, Tujuan dan Strategi (Bobot: 15%)
            std1_score = (
                metrics['overall_quality_score'] * 0.6 +
                metrics['learning_engagement_mean'] * 0.4
            ) * 0.15
            
            # Standar 2: Tata Pamong, Tata Kelola dan Kerjasama (Bobot: 10%)
            std2_score = (
                metrics['faculty_interaction_quality_mean'] * 0.5 +
                metrics['academic_support_quality_mean'] * 0.5
            ) * 0.10
            
            # Standar 3: Mahasiswa (Bobot: 20%)
            std3_score = (
                metrics['ipk_mean'] * 0.3 +
                metrics['graduation_rate_mean'] * 0.3 +
                metrics['timely_graduation_rate_mean'] * 0.2 +
                (1 - metrics['at_risk_students_mean']) * 0.2
            ) * 0.20
            
            # Standar 4: Sumber Daya Manusia (Bobot: 15%)
            std4_score = (
                metrics['faculty_interaction_quality_mean'] * 0.6 +
                metrics['academic_support_quality_mean'] * 0.4
            ) * 0.15
            
            # Standar 5: Keuangan, Sarana dan Prasarana (Bobot: 10%)
            std5_score = (
                metrics['academic_support_quality_mean'] * 0.5 +
                metrics['learning_engagement_mean'] * 0.5
            ) * 0.10
            
            # Standar 6: Pendidikan (Bobot: 20%)
            std6_score = (
                metrics['program_completion_rate_mean'] * 0.4 +
                metrics['satisfactory_progress_mean'] * 0.3 +
                metrics['academic_excellence_mean'] * 0.3
            ) * 0.20
            
            # Standar 7: Penelitian (Bobot: 5%)
            std7_score = metrics['academic_excellence_mean'] * 0.05
            
            # Standar 8: Pengabdian kepada Masyarakat (Bobot: 5%)
            std8_score = metrics['learning_engagement_mean'] * 0.05
            
            total_score = (
                std1_score + std2_score + std3_score + std4_score +
                std5_score + std6_score + std7_score + std8_score
            ) * 100  # Convert to percentage
            
            # Tentukan prediksi akreditasi
            if total_score >= 85:
                accreditation_pred = 'A (Unggul)'
            elif total_score >= 70:
                accreditation_pred = 'B (Baik)'
            elif total_score >= 60:
                accreditation_pred = 'C (Cukup)'
            else:
                accreditation_pred = 'Tidak Terakreditasi'
            
            accreditation_scores.append({
                'program_studi': program,
                'accreditation_score': total_score,
                'accreditation_prediction': accreditation_pred,
                'std1_score': std1_score * 100,
                'std2_score': std2_score * 100,
                'std3_score': std3_score * 100,
                'std4_score': std4_score * 100,
                'std5_score': std5_score * 100,
                'std6_score': std6_score * 100,
                'std7_score': std7_score * 100,
                'std8_score': std8_score * 100
            })
        
        self.accreditation_df = pd.DataFrame(accreditation_scores)
        self.program_metrics = self.program_metrics.merge(
            self.accreditation_df[['program_studi', 'accreditation_score', 'accreditation_prediction']],
            left_index=True, right_on='program_studi', how='left'
        )
        
        print("📊 Prediksi Akreditasi:")
        for _, row in self.accreditation_df.iterrows():
            print(f"   • {row['program_studi']}: {row['accreditation_score']:.1f} → {row['accreditation_prediction']}")
        
        return self.accreditation_df
    
    def identify_improvement_areas(self):
        """Identifikasi area yang perlu perbaikan"""
        print("\n🔍 Mengidentifikasi area perbaikan...")
        
        improvement_areas = []
        
        for program, metrics in self.program_metrics.iterrows():
            areas = []
            
            # Analisis berdasarkan metrics
            if metrics['at_risk_students_mean'] > 0.3:
                areas.append("Tingginya jumlah mahasiswa berisiko")
            
            if metrics['timely_graduation_rate_mean'] < 0.6:
                areas.append("Rendahnya tingkat kelulusan tepat waktu")
            
            if metrics['ipk_mean'] < 3.0:
                areas.append("Rata-rata IPK di bawah standar")
            
            if metrics['learning_engagement_mean'] < 0.5:
                areas.append("Keterlibatan belajar yang rendah")
            
            if metrics['academic_support_quality_mean'] < 0.5:
                areas.append("Kualitas dukungan akademik perlu ditingkatkan")
            
            if metrics['faculty_interaction_quality_mean'] < 0.5:
                areas.append("Interaksi dosen-mahasiswa perlu ditingkatkan")
            
            if areas:
                improvement_areas.append({
                    'program_studi': program,
                    'accreditation_score': metrics['accreditation_score'],
                    'accreditation_prediction': metrics['accreditation_prediction'],
                    'improvement_areas': ' | '.join(areas[:3]),  # Maksimal 3 area
                    'priority_level': 'Tinggi' if len(areas) >= 3 else 'Sedang' if len(areas) >= 2 else 'Rendah'
                })
        
        self.improvement_df = pd.DataFrame(improvement_areas)
        
        print("🚨 Program yang Memerlukan Perhatian Khusus:")
        high_priority = self.improvement_df[self.improvement_df['priority_level'] == 'Tinggi']
        for _, row in high_priority.iterrows():
            print(f"   • {row['program_studi']}: {row['improvement_areas']}")
        
        return self.improvement_df
    
    def create_quality_dashboard(self):
        """Buat dashboard kualitas dan akreditasi"""
        print("\n📈 Membuat dashboard kualitas...")
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('DASHBOARD ANALISIS TREN AKREDITASI & MUTU PENDIDIKAN', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # 1. Accreditation Score Distribution
        if hasattr(self, 'accreditation_df'):
            accreditation_counts = self.accreditation_df['accreditation_prediction'].value_counts()
            colors = ['green', 'lightgreen', 'orange', 'red']
            axes[0, 0].pie(accreditation_counts.values, labels=accreditation_counts.index, 
                          autopct='%1.1f%%', colors=colors[:len(accreditation_counts)], startangle=90)
            axes[0, 0].set_title('Distribusi Prediksi Akreditasi', fontweight='bold')
        
        # 2. Program Quality by Cluster
        if 'quality_cluster_label' in self.program_metrics.columns:
            cluster_quality = self.program_metrics.groupby('quality_cluster_label')['overall_quality_score'].mean()
            bars = axes[0, 1].bar(cluster_quality.index, cluster_quality.values, 
                                color=plt.cm.Set3(np.linspace(0, 1, len(cluster_quality))))
            axes[0, 1].set_title('Rata-rata Kualitas per Cluster', fontweight='bold')
            axes[0, 1].set_ylabel('Overall Quality Score')
            axes[0, 1].tick_params(axis='x', rotation=45)
            axes[0, 1].grid(True, alpha=0.3)
            
            # Tambahkan nilai di atas bar
            for bar, value in zip(bars, cluster_quality.values):
                axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                               f'{value:.3f}', ha='center', va='bottom')
        
        # 3. Key Performance Indicators
        kpi_metrics = ['ipk_mean', 'graduation_rate_mean', 'timely_graduation_rate_mean', 'academic_excellence_mean']
        kpi_data = self.program_metrics[kpi_metrics].mean()
        
        x_pos = np.arange(len(kpi_data))
        bars = axes[0, 2].bar(x_pos, kpi_data.values, color=['blue', 'green', 'orange', 'red'], alpha=0.7)
        axes[0, 2].set_title('Key Performance Indicators', fontweight='bold')
        axes[0, 2].set_ylabel('Nilai Rata-rata')
        axes[0, 2].set_xticks(x_pos)
        axes[0, 2].set_xticklabels(['IPK', 'Kelulusan', 'Tepat Waktu', 'Excellence'], rotation=45)
        axes[0, 2].grid(True, alpha=0.3)
        
        # Tambahkan nilai di atas bar
        for bar, value in zip(bars, kpi_data.values):
            axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{value:.3f}', ha='center', va='bottom')
        
        # 4. Improvement Areas Analysis
        if hasattr(self, 'improvement_df'):
            priority_counts = self.improvement_df['priority_level'].value_counts()
            colors = ['red', 'orange', 'yellow']
            bars = axes[1, 0].bar(priority_counts.index, priority_counts.values, 
                                color=colors, alpha=0.7)
            axes[1, 0].set_title('Distribusi Level Prioritas Perbaikan', fontweight='bold')
            axes[1, 0].set_ylabel('Jumlah Program Studi')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Tambahkan nilai di atas bar
            for bar, value in zip(bars, priority_counts.values):
                axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                               f'{value}', ha='center', va='bottom')
        
        # 5. Accreditation Standards Performance
        if hasattr(self, 'accreditation_df'):
            std_columns = [col for col in self.accreditation_df.columns if 'std' in col and 'score' in col]
            std_performance = self.accreditation_df[std_columns].mean()
            
            bars = axes[1, 1].bar(range(len(std_performance)), std_performance.values, 
                                color=plt.cm.viridis(np.linspace(0, 1, len(std_performance))))
            axes[1, 1].set_title('Kinerja Standar Akreditasi', fontweight='bold')
            axes[1, 1].set_ylabel('Skor Rata-rata')
            axes[1, 1].set_xticks(range(len(std_performance)))
            axes[1, 1].set_xticklabels([f'Std {i+1}' for i in range(len(std_performance))], rotation=45)
            axes[1, 1].grid(True, alpha=0.3)
            
            # Tambahkan nilai di atas bar
            for i, (bar, value) in enumerate(zip(bars, std_performance.values)):
                axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                               f'{value:.1f}', ha='center', va='bottom')
        
        # 6. Quality Trends Over Time (jika ada data tahunan)
        if hasattr(self, 'yearly_metrics') and len(self.yearly_metrics) > 1:
            years = self.yearly_metrics.index
            metrics_to_plot = ['ipk', 'graduation_rate', 'timely_graduation_rate']
            
            for i, metric in enumerate(metrics_to_plot):
                if metric in self.yearly_metrics.columns:
                    axes[1, 2].plot(years, self.yearly_metrics[metric], 
                                   marker='o', label=metric, linewidth=2)
            
            axes[1, 2].set_title('Tren Kualitas Over Time', fontweight='bold')
            axes[1, 2].set_xlabel('Tahun Masuk')
            axes[1, 2].set_ylabel('Nilai')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('analisis_akreditasi_mutu.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_accreditation_report(self):
        """Generate laporan akreditasi komprehensif"""
        print("\n📋 Generate laporan akreditasi...")
        
        print("\n" + "="*80)
        print("🎓 LAPORAN ANALISIS TREN AKREDITASI & MUTU PENDIDIKAN")
        print("="*80)
        
        # Summary Statistics
        total_programs = len(self.program_metrics)
        avg_accreditation_score = self.program_metrics['accreditation_score'].mean()
        programs_with_A = len(self.program_metrics[self.program_metrics['accreditation_prediction'] == 'A (Unggul)'])
        
        print(f"\n📊 SUMMARY STATISTICS:")
        print(f"   • Total Program Studi: {total_programs}")
        print(f"   • Rata-rata Skor Akreditasi: {avg_accreditation_score:.1f}")
        print(f"   • Program Prediksi Akreditasi A: {programs_with_A}")
        print(f"   • Program Berkinerja Tinggi: {len(self.program_metrics[self.program_metrics['overall_quality_score'] >= 0.7])}")
        
        print(f"\n🏆 TOP 5 PROGRAM STUDI BERKINERJA TINGGI:")
        top_programs = self.program_metrics.nlargest(5, 'overall_quality_score')
        for i, (program, row) in enumerate(top_programs.iterrows(), 1):
            print(f"   {i}. {program}")
            print(f"      - Skor Kualitas: {row['overall_quality_score']:.3f}")
            print(f"      - Prediksi Akreditasi: {row['accreditation_prediction']}")
            print(f"      - IPK Rata-rata: {row['ipk_mean']:.2f}")
            print(f"      - Tingkat Kelulusan: {row['graduation_rate_mean']:.1%}")
        
        print(f"\n🚨 PROGRAM YANG MEMERLUKAN PERHATIAN:")
        if hasattr(self, 'improvement_df'):
            high_priority = self.improvement_df[self.improvement_df['priority_level'] == 'Tinggi']
            for _, row in high_priority.iterrows():
                print(f"   • {row['program_studi']}")
                print(f"      - Skor Akreditasi: {row['accreditation_score']:.1f}")
                print(f"      - Area Perbaikan: {row['improvement_areas']}")
        
        print(f"\n💡 REKOMENDASI STRATEGIS:")
        recommendations = [
            "Tingkatkan program tutoring untuk mahasiswa berisiko",
            "Optimalkan sistem monitoring dan early warning",
            "Perkuat interaksi dosen-mahasiswa melalui program mentoring",
            "Tingkatkan kualitas dukungan akademik dan fasilitas belajar",
            "Implementasikan sistem reward untuk program studi berkinerja tinggi",
            "Kembangkan program pembinaan untuk program studi yang memerlukan perbaikan"
        ]
        
        for i, reco in enumerate(recommendations, 1):
            print(f"   {i}. {reco}")
    
    def save_analysis_results(self):
        """Simpan semua hasil analisis"""
        print("\n💾 Menyimpan hasil analisis...")
        
        with pd.ExcelWriter('hasil_analisis_akreditasi_mutu.xlsx', engine='openpyxl') as writer:
            
            # Sheet 1: Program Performance Metrics
            self.program_metrics.to_excel(writer, sheet_name='Performance_Program_Studi', index=True)
            
            # Sheet 2: Accreditation Predictions
            if hasattr(self, 'accreditation_df'):
                self.accreditation_df.to_excel(writer, sheet_name='Prediksi_Akreditasi', index=False)
            
            # Sheet 3: Improvement Areas
            if hasattr(self, 'improvement_df'):
                self.improvement_df.to_excel(writer, sheet_name='Area_Perbaikan', index=False)
            
            # Sheet 4: Yearly Trends
            if hasattr(self, 'yearly_metrics'):
                self.yearly_metrics.to_excel(writer, sheet_name='Tren_Tahunan', index=True)
            
            # Sheet 5: Summary Statistics
            summary_data = {
                'Metric': [
                    'Total Program Studi',
                    'Rata-rata Skor Akreditasi',
                    'Program Prediksi Akreditasi A',
                    'Program Prediksi Akreditasi B', 
                    'Program Prediksi Akreditasi C',
                    'Program Berkinerja Tinggi',
                    'Program Perlu Perbaikan'
                ],
                'Value': [
                    len(self.program_metrics),
                    self.program_metrics['accreditation_score'].mean(),
                    len(self.program_metrics[self.program_metrics['accreditation_prediction'] == 'A (Unggul)']),
                    len(self.program_metrics[self.program_metrics['accreditation_prediction'] == 'B (Baik)']),
                    len(self.program_metrics[self.program_metrics['accreditation_prediction'] == 'C (Cukup)']),
                    len(self.program_metrics[self.program_metrics['overall_quality_score'] >= 0.7]),
                    len(self.improvement_df) if hasattr(self, 'improvement_df') else 0
                ]
            }
            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name='Summary_Statistics', index=False)
        
        print("✅ Hasil analisis disimpan ke 'hasil_analisis_akreditasi_mutu.xlsx'")
    
    def run_pipeline(self, data_path):
        """Jalankan seluruh pipeline analisis"""
        print("🎓 MEMULAI ANALISIS TREN AKREDITASI & MUTU PENDIDIKAN")
        print("=" * 60)
        
        # Step 1: Load data
        if not self.load_data(data_path):
            return
        
        # Step 2: Calculate accreditation metrics
        self.calculate_accreditation_metrics()
        
        # Step 3: Analyze program performance
        self.analyze_program_performance()
        
        # Step 4: Analyze trends over time
        self.analyze_trends_over_time()
        
        # Step 5: Perform cluster analysis
        self.perform_cluster_analysis()
        
        # Step 6: Calculate accreditation scores
        self.calculate_accreditation_scores()
        
        # Step 7: Identify improvement areas
        self.identify_improvement_areas()
        
        # Step 8: Create quality dashboard
        self.create_quality_dashboard()
        
        # Step 9: Generate accreditation report
        self.generate_accreditation_report()
        
        # Step 10: Save results
        self.save_analysis_results()
        
        print("\n" + "="*60)
        print("✅ ANALISIS TREN AKREDITASI & MUTU SELESAI!")
        print("="*60)
        print(f"\n📁 OUTPUT YANG DIHASILKAN:")
        print(f"   • 📊 analisis_akreditasi_mutu.png - Dashboard visual")
        print(f"   • 📋 hasil_analisis_akreditasi_mutu.xlsx - Laporan lengkap (5 sheets)")
        print(f"   • 🎯 {len(self.program_metrics)} program studi dianalisis")
        print(f"   • 🚨 {len(self.improvement_df) if hasattr(self, 'improvement_df') else 0} program perlu perbaikan")

# ===== EKSEKUSI =====
def main():
    """Fungsi utama"""
    
    # Inisialisasi analyzer
    analyzer = AccreditationQualityAnalyzer(seed=42)
    
    # Jalankan pipeline
    data_file = 'dataset_mahasiswa_komprehensif.xlsx'  # Ganti dengan path file Anda
    analyzer.run_pipeline(data_file)

if __name__ == "__main__":
    main()