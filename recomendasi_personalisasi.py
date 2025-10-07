import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

class PersonalizedLearningRecommender:
    """
    Sistem Rekomendasi Personalisasi Pembelajaran untuk Mahasiswa
    """
    
    def __init__(self, seed=42):
        self.seed = seed
        self.scaler = StandardScaler()
        self.recommendations = {}
        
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
    
    def analyze_learning_profiles(self):
        """Analisis profil belajar mahasiswa"""
        print("\n🔍 Menganalisis profil belajar mahasiswa...")
        
        df_processed = self.df.copy()
        
        # 1. Learning Style Indicators
        df_processed['visual_learner_score'] = (
            (df_processed['penggunaan_platform_online'] / 10) * 0.4 +
            (df_processed['frekuensi_perpustakaan'] / 30) * 0.3 +
            (df_processed['partisipasi_seminar'] / 10) * 0.3
        )
        
        df_processed['social_learner_score'] = (
            (df_processed['interaksi_sosial'] / 10) * 0.5 +
            (df_processed['jumlah_organisasi'] / 3) * 0.3 +
            (df_processed['frekuensi_konsultasi_dosen'] / 12) * 0.2
        )
        
        df_processed['independent_learner_score'] = (
            (df_processed['keteraturan_belajar'] / 10) * 0.4 +
            (df_processed['manajemen_waktu'] / 10) * 0.4 +
            ((10 - df_processed['tingkat_stres']) / 10) * 0.2
        )
        
        # 2. Academic Strength Analysis
        df_processed['theory_strength'] = (
            (df_processed['rata_rata_nilai_uts'] / 100) * 0.6 +
            (df_processed['ipk'] / 4.0) * 0.4
        )
        
        df_processed['practice_strength'] = (
            (df_processed['rata_rata_nilai_tugas'] / 100) * 0.7 +
            (df_processed['motivasi_belajar'] / 10) * 0.3
        )
        
        df_processed['exam_strength'] = (
            (df_processed['rata_rata_nilai_uas'] / 100) * 0.8 +
            ((10 - df_processed['tingkat_stres']) / 10) * 0.2
        )
        
        # 3. Learning Needs Assessment
        df_processed['need_theory_support'] = (1 - df_processed['theory_strength']) * 0.4
        df_processed['need_practice_support'] = (1 - df_processed['practice_strength']) * 0.3
        df_processed['need_exam_support'] = (1 - df_processed['exam_strength']) * 0.3
        
        # 4. Motivation and Engagement Level
        conditions = [
            df_processed['motivasi_belajar'] >= 8,
            df_processed['motivasi_belajar'] >= 6,
            df_processed['motivasi_belajar'] >= 4,
            df_processed['motivasi_belajar'] < 4
        ]
        choices = ['Sangat Termotivasi', 'Termotivasi', 'Kurang Termotivasi', 'Tidak Termotivasi']
        df_processed['motivation_level'] = np.select(conditions, choices, default='Termotivasi')
        
        # 5. Stress Management Need
        df_processed['stress_management_need'] = np.where(
            df_processed['tingkat_stres'] >= 7, 'Tinggi',
            np.where(df_processed['tingkat_stres'] >= 5, 'Sedang', 'Rendah')
        )
        
        self.df_processed = df_processed
        print("✅ Analisis profil belajar selesai")
        
    def cluster_students(self):
        """Clustering mahasiswa berdasarkan profil belajar"""
        print("\n🎯 Melakukan clustering mahasiswa...")
        
        clustering_features = [
            'visual_learner_score', 'social_learner_score', 'independent_learner_score',
            'theory_strength', 'practice_strength', 'exam_strength',
            'need_theory_support', 'need_practice_support', 'need_exam_support',
            'motivasi_belajar', 'tingkat_stres', 'manajemen_waktu'
        ]
        
        available_features = [f for f in clustering_features if f in self.df_processed.columns]
        X_cluster = self.df_processed[available_features].fillna(0)
        
        # Standardisasi
        X_cluster_scaled = self.scaler.fit_transform(X_cluster)
        
        # Cari jumlah cluster optimal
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
        
        # Final clustering
        final_clusters = best_kmeans.fit_predict(X_cluster_scaled)
        self.df_processed['learning_cluster'] = final_clusters
        
        # Analisis karakteristik cluster
        cluster_profiles = self.df_processed.groupby('learning_cluster').agg({
            'visual_learner_score': 'mean',
            'social_learner_score': 'mean',
            'independent_learner_score': 'mean',
            'theory_strength': 'mean',
            'practice_strength': 'mean',
            'exam_strength': 'mean',
            'motivasi_belajar': 'mean',
            'tingkat_stres': 'mean'
        }).round(3)
        
        # Beri label yang meaningful untuk setiap cluster
        cluster_labels = {}
        learning_styles = {}
        
        for cluster_id in range(best_k):
            visual_score = cluster_profiles.loc[cluster_id, 'visual_learner_score']
            social_score = cluster_profiles.loc[cluster_id, 'social_learner_score']
            independent_score = cluster_profiles.loc[cluster_id, 'independent_learner_score']
            theory_strength = cluster_profiles.loc[cluster_id, 'theory_strength']
            practice_strength = cluster_profiles.loc[cluster_id, 'practice_strength']
            motivation = cluster_profiles.loc[cluster_id, 'motivasi_belajar']
            stress = cluster_profiles.loc[cluster_id, 'tingkat_stres']
            
            # Tentukan learning style dominan
            learning_style_scores = {
                'Visual': visual_score,
                'Social': social_score,
                'Independent': independent_score
            }
            dominant_style = max(learning_style_scores, key=learning_style_scores.get)
            
            # Tentukan strength profile
            if theory_strength > practice_strength:
                strength_profile = 'Theory-Oriented'
            else:
                strength_profile = 'Practice-Oriented'
            
            # Tentukan motivation level
            if motivation >= 7:
                motivation_profile = 'High Motivation'
            elif motivation >= 5:
                motivation_profile = 'Moderate Motivation'
            else:
                motivation_profile = 'Low Motivation'
            
            cluster_labels[cluster_id] = f"{dominant_style} Learner - {strength_profile}"
            learning_styles[cluster_id] = {
                'dominant_style': dominant_style,
                'strength_profile': strength_profile,
                'motivation_level': motivation_profile,
                'stress_level': 'High' if stress >= 7 else 'Moderate' if stress >= 5 else 'Low'
            }
        
        self.df_processed['learning_profile'] = self.df_processed['learning_cluster'].map(cluster_labels)
        self.learning_styles = learning_styles
        
        print(f"📈 Clustering Results (k={best_k}, silhouette={best_score:.3f}):")
        for cluster_id, profile in cluster_labels.items():
            count = (self.df_processed['learning_cluster'] == cluster_id).sum()
            style_info = learning_styles[cluster_id]
            print(f"   • Cluster {cluster_id}: {profile}")
            print(f"     - Jumlah: {count} mahasiswa")
            print(f"     - Gaya Belajar: {style_info['dominant_style']}")
            print(f"     - Motivasi: {style_info['motivation_level']}")
        
        self.cluster_model = best_kmeans
        
    def generate_personalized_recommendations(self):
        """Generate rekomendasi personalisasi untuk setiap mahasiswa"""
        print("\n💡 Generate rekomendasi personalisasi...")
        
        recommendations_data = []
        
        for idx, student in self.df_processed.iterrows():
            student_id = student['id_mahasiswa']
            learning_profile = student['learning_profile']
            cluster_id = student['learning_cluster']
            style_info = self.learning_styles[cluster_id]
            
            # Base recommendations berdasarkan learning style
            base_recommendations = self._get_base_recommendations(style_info)
            
            # Custom recommendations berdasarkan kebutuhan spesifik
            custom_recommendations = self._get_custom_recommendations(student)
            
            # Resource recommendations
            resource_recommendations = self._get_resource_recommendations(student, style_info)
            
            # Study plan recommendations
            study_plan = self._get_study_plan_recommendations(student)
            
            recommendations_data.append({
                'id_mahasiswa': student_id,
                'nama': student['nama'],
                'program_studi': student.get('program_studi', 'N/A'),
                'learning_profile': learning_profile,
                'motivation_level': student['motivation_level'],
                'stress_management_need': student['stress_management_need'],
                'base_recommendations': ' | '.join(base_recommendations),
                'custom_recommendations': ' | '.join(custom_recommendations),
                'resource_recommendations': ' | '.join(resource_recommendations),
                'study_plan': ' | '.join(study_plan),
                'priority_level': self._calculate_priority_level(student)
            })
        
        self.recommendations_df = pd.DataFrame(recommendations_data)
        return self.recommendations_df
    
    def _get_base_recommendations(self, style_info):
        """Rekomendasi dasar berdasarkan learning style"""
        dominant_style = style_info['dominant_style']
        strength_profile = style_info['strength_profile']
        motivation_level = style_info['motivation_level']
        
        recommendations = []
        
        # Recommendations berdasarkan learning style
        if dominant_style == 'Visual':
            recommendations.extend([
                "Gunakan diagram, mind maps, dan visual aids",
                "Tonton video pembelajaran dan tutorial",
                "Gunakan aplikasi dengan interface visual",
                "Buat catatan berwarna dan terstruktur"
            ])
        elif dominant_style == 'Social':
            recommendations.extend([
                "Bergabung dengan study group",
                "Diskusikan materi dengan teman",
                "Ikuti forum diskusi online",
                "Presentasikan materi kepada orang lain"
            ])
        else:  # Independent
            recommendations.extend([
                "Buat jadwal belajar mandiri yang terstruktur",
                "Gunakan platform belajar online",
                "Rekam progres belajar secara mandiri",
                "Tetapkan target belajar mingguan"
            ])
        
        # Recommendations berdasarkan strength profile
        if strength_profile == 'Theory-Oriented':
            recommendations.extend([
                "Fokus pada pemahaman konsep fundamental",
                "Baca textbook dan materi teori",
                "Ikuti kuliah tambahan tentang teori"
            ])
        else:
            recommendations.extend([
                "Perbanyak latihan soal dan studi kasus",
                "Ikuti workshop dan praktikum",
                "Kerjakan proyek nyata untuk aplikasi praktis"
            ])
        
        # Recommendations berdasarkan motivation level
        if motivation_level == 'Low Motivation':
            recommendations.extend([
                "Tetapkan target kecil yang achievable",
                "Cari mentor atau pembimbing",
                "Ikuti program motivasi dan coaching"
            ])
        
        return recommendations[:6]  # Batasi jumlah rekomendasi
    
    def _get_custom_recommendations(self, student):
        """Rekomendasi custom berdasarkan kebutuhan spesifik"""
        recommendations = []
        
        # Berdasarkan IPK
        if student['ipk'] < 2.5:
            recommendations.append("Ikuti program tutoring intensif")
        elif student['ipk'] < 3.0:
            recommendations.append("Tingkatkan konsistensi belajar")
        
        # Berdasarkan kehadiran
        if student['persentase_kehadiran'] < 75:
            recommendations.append("Tingkatkan frekuensi kehadiran di kelas")
        
        # Berdasarkan stres
        if student['tingkat_stres'] >= 7:
            recommendations.extend([
                "Ikuti sesi konseling stres akademik",
                "Praktikkan teknik relaksasi dan manajemen waktu",
                "Jaga work-life balance yang sehat"
            ])
        
        # Berdasarkan motivasi
        if student['motivasi_belajar'] < 5:
            recommendations.extend([
                "Cari mentor atau role model akademik",
                "Ikuti workshop motivasi dan goal setting",
                "Break down tujuan besar menjadi target kecil"
            ])
        
        # Berdasarkan kebutuhan spesifik
        if student['need_theory_support'] > 0.6:
            recommendations.append("Fokus pada penguatan konsep teori dasar")
        if student['need_practice_support'] > 0.6:
            recommendations.append("Perbanyak latihan soal dan studi kasus")
        if student['need_exam_support'] > 0.6:
            recommendations.append("Ikuti program persiapan ujian dan manajemen waktu ujian")
        
        return recommendations
    
    def _get_resource_recommendations(self, student, style_info):
        """Rekomendasi resources berdasarkan profil"""
        resources = []
        dominant_style = style_info['dominant_style']
        program_studi = student.get('program_studi', '').lower()
        
        # General resources
        resources.extend([
            "Platform e-learning kampus",
            "Perpustakaan digital universitas",
            "Academic writing center"
        ])
        
        # Style-specific resources
        if dominant_style == 'Visual':
            resources.extend([
                "Khan Academy videos",
                "YouTube educational channels",
                "Infographic learning materials"
            ])
        elif dominant_style == 'Social':
            resources.extend([
                "Study group platforms",
                "Online discussion forums",
                "Peer tutoring programs"
            ])
        else:  # Independent
            resources.extend([
                "Self-paced online courses",
                "Digital flashcards apps",
                "Progress tracking tools"
            ])
        
        # Program studi specific resources
        if 'teknik' in program_studi or 'informatika' in program_studi:
            resources.extend(["Coding practice platforms", "Technical project repositories"])
        elif 'manajemen' in program_studi or 'ekonomi' in program_studi:
            resources.extend(["Business case studies", "Economic databases"])
        elif 'hukum' in program_studi:
            resources.extend(["Legal case databases", "Moot court practice"])
        
        return resources[:5]
    
    def _get_study_plan_recommendations(self, student):
        """Rekomendasi rencana belajar"""
        study_plan = []
        
        # Berdasarkan kekuatan dan kelemahan
        if student['theory_strength'] < student['practice_strength']:
            study_plan.extend([
                "Alokasi waktu: 60% teori, 40% praktik",
                "Review konsep sebelum latihan soal",
                "Fokus pada pemahaman fundamental"
            ])
        else:
            study_plan.extend([
                "Alokasi waktu: 40% teori, 60% praktik",
                "Perbanyak latihan soal aplikatif",
                "Kerjakan studi kasus nyata"
            ])
        
        # Berdasarkan motivasi
        if student['motivasi_belajar'] >= 7:
            study_plan.extend([
                "Target belajar: 2-3 jam/hari",
                "Review mingguan progress",
                "Challenge diri dengan materi advanced"
            ])
        elif student['motivasi_belajar'] >= 5:
            study_plan.extend([
                "Target belajar: 1-2 jam/hari", 
                "Break session menjadi 25 menit",
                "Gunakan reward system"
            ])
        else:
            study_plan.extend([
                "Target belajar: 30-45 menit/hari",
                "Fokus pada konsistensi, bukan durasi",
                "Cari study partner untuk accountability"
            ])
        
        return study_plan
    
    def _calculate_priority_level(self, student):
        """Hitung level prioritas untuk intervensi"""
        priority_score = (
            (1 - student['ipk'] / 4.0) * 0.3 +
            ((100 - student['persentase_kehadiran']) / 100) * 0.2 +
            ((10 - student['motivasi_belajar']) / 10) * 0.2 +
            (student['tingkat_stres'] / 10) * 0.2 +
            (student['need_theory_support'] + student['need_practice_support'] + student['need_exam_support']) * 0.1
        )
        
        if priority_score > 0.7:
            return 'Tinggi'
        elif priority_score > 0.4:
            return 'Sedang'
        else:
            return 'Rendah'
    
    def create_visualizations(self):
        """Buat visualisasi untuk rekomendasi personalisasi"""
        print("\n📈 Membuat visualisasi rekomendasi...")
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        fig.suptitle('SISTEM REKOMENDASI PERSONALISASI PEMBELAJARAN', 
                    fontsize=16, fontweight='bold', y=0.95)
        
        # 1. Learning Profile Distribution
        profile_counts = self.df_processed['learning_profile'].value_counts()
        axes[0, 0].pie(profile_counts.values, labels=profile_counts.index, autopct='%1.1f%%',
                      startangle=90, colors=plt.cm.Set3(np.linspace(0, 1, len(profile_counts))))
        axes[0, 0].set_title('Distribusi Profil Belajar', fontweight='bold')
        
        # 2. Learning Styles Comparison (Bar Chart sebagai pengganti Radar Chart)
        styles_summary = self.df_processed[['visual_learner_score', 'social_learner_score', 
                                          'independent_learner_score']].mean()
        
        categories = ['Visual', 'Social', 'Independent']
        values = styles_summary.values
        
        bars = axes[0, 1].bar(categories, values, color=['red', 'blue', 'green'], alpha=0.7)
        axes[0, 1].set_title('Rata-rata Score Gaya Belajar', fontweight='bold')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Tambahkan nilai di atas bar
        for bar, value in zip(bars, values):
            axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{value:.2f}', ha='center', va='bottom')
        
        # 3. Academic Strengths
        strengths = self.df_processed[['theory_strength', 'practice_strength', 'exam_strength']].mean()
        bars2 = axes[0, 2].bar(strengths.index, strengths.values, color=['blue', 'green', 'red'], alpha=0.7)
        axes[0, 2].set_title('Kekuatan Akademik Rata-rata', fontweight='bold')
        axes[0, 2].set_ylabel('Score')
        axes[0, 2].tick_params(axis='x', rotation=45)
        axes[0, 2].grid(True, alpha=0.3)
        
        # Tambahkan nilai di atas bar
        for bar, value in zip(bars2, strengths.values):
            axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                           f'{value:.2f}', ha='center', va='bottom')
        
        # 4. Motivation Level Distribution
        motivation_counts = self.df_processed['motivation_level'].value_counts()
        colors = ['green', 'lightgreen', 'orange', 'red']
        bars3 = axes[1, 0].bar(motivation_counts.index, motivation_counts.values, color=colors, alpha=0.7)
        axes[1, 0].set_title('Distribusi Level Motivasi', fontweight='bold')
        axes[1, 0].set_ylabel('Jumlah Mahasiswa')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True, alpha=0.3)
        
        # Tambahkan nilai di atas bar
        for bar, value in zip(bars3, motivation_counts.values):
            axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                           f'{value}', ha='center', va='bottom')
        
        # 5. Priority Level Distribution
        if 'priority_level' in self.recommendations_df.columns:
            priority_counts = self.recommendations_df['priority_level'].value_counts()
            colors_priority = ['red', 'orange', 'green']
            bars4 = axes[1, 1].bar(priority_counts.index, priority_counts.values, 
                                  color=colors_priority, alpha=0.7)
            axes[1, 1].set_title('Distribusi Level Prioritas', fontweight='bold')
            axes[1, 1].set_ylabel('Jumlah Mahasiswa')
            axes[1, 1].grid(True, alpha=0.3)
            
            # Tambahkan nilai di atas bar
            for bar, value in zip(bars4, priority_counts.values):
                axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                               f'{value}', ha='center', va='bottom')
        
        # 6. Learning Needs by Program Studi
        if 'program_studi' in self.df_processed.columns:
            needs_by_prodi = self.df_processed.groupby('program_studi')[
                ['need_theory_support', 'need_practice_support', 'need_exam_support']
            ].mean()
            
            # Ambil top 5 program studi
            top_prodi = needs_by_prodi.mean(axis=1).nlargest(5).index
            needs_by_prodi = needs_by_prodi.loc[top_prodi]
            
            x_pos = np.arange(len(needs_by_prodi))
            width = 0.25
            
            axes[1, 2].bar(x_pos - width, needs_by_prodi['need_theory_support'], width, 
                          label='Butuh Teori', alpha=0.7)
            axes[1, 2].bar(x_pos, needs_by_prodi['need_practice_support'], width, 
                          label='Butuh Praktik', alpha=0.7)
            axes[1, 2].bar(x_pos + width, needs_by_prodi['need_exam_support'], width, 
                          label='Butuh Ujian', alpha=0.7)
            
            axes[1, 2].set_xlabel('Program Studi')
            axes[1, 2].set_ylabel('Tingkat Kebutuhan')
            axes[1, 2].set_title('Kebutuhan Belajar per Program Studi', fontweight='bold')
            axes[1, 2].set_xticks(x_pos)
            axes[1, 2].set_xticklabels(needs_by_prodi.index, rotation=45, ha='right')
            axes[1, 2].legend()
            axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('rekomendasi_personalisasi_pembelajaran.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_detailed_reports(self):
        """Generate laporan detail untuk setiap mahasiswa"""
        print("\n📋 Generate laporan detail...")
        
        # Sample reports untuk 5 mahasiswa
        sample_students = self.recommendations_df.head(5)
        
        print("\n" + "="*80)
        print("📊 LAPORAN REKOMENDASI PERSONALISASI PEMBELAJARAN")
        print("="*80)
        
        for _, student in sample_students.iterrows():
            print(f"\n🎯 REKOMENDASI UNTUK: {student['nama']}")
            print(f"   📚 Program Studi: {student['program_studi']}")
            print(f"   🎨 Profil Belajar: {student['learning_profile']}")
            print(f"   💪 Level Motivasi: {student['motivation_level']}")
            print(f"   🚨 Level Prioritas: {student['priority_level']}")
            
            print(f"\n   📝 REKOMENDASI UTAMA:")
            recommendations = student['base_recommendations'].split(' | ')
            for i, rec in enumerate(recommendations[:3], 1):
                print(f"      {i}. {rec}")
            
            print(f"\n   🎯 REKOMENDASI KHUSUS:")
            custom_recs = student['custom_recommendations'].split(' | ')
            for i, rec in enumerate(custom_recs[:2], 1):
                print(f"      {i}. {rec}")
            
            print(f"\n   📚 RESOURCES YANG DISARANKAN:")
            resources = student['resource_recommendations'].split(' | ')
            for i, res in enumerate(resources[:3], 1):
                print(f"      {i}. {res}")
            
            print(f"\n   🗓️  RENCANA BELAJAR:")
            study_plan = student['study_plan'].split(' | ')
            for i, plan in enumerate(study_plan[:2], 1):
                print(f"      {i}. {plan}")
            
            print("-" * 60)
    
    def save_recommendations(self):
        """Simpan semua rekomendasi"""
        print("\n💾 Menyimpan rekomendasi...")
        
        with pd.ExcelWriter('rekomendasi_personalisasi_pembelajaran.xlsx', engine='openpyxl') as writer:
            
            # Sheet 1: Rekomendasi untuk semua mahasiswa
            self.recommendations_df.to_excel(writer, sheet_name='Rekomendasi_Individu', index=False)
            
            # Sheet 2: Summary by Learning Profile
            profile_summary = self.recommendations_df.groupby('learning_profile').agg({
                'id_mahasiswa': 'count',
                'priority_level': lambda x: (x == 'Tinggi').mean()
            }).round(3)
            profile_summary.columns = ['Jumlah_Mahasiswa', 'Persentase_Prioritas_Tinggi']
            profile_summary.to_excel(writer, sheet_name='Summary_Profil_Belajar')
            
            # Sheet 3: Resource Recommendations by Profile
            resource_mapping = {}
            for profile in self.recommendations_df['learning_profile'].unique():
                profile_data = self.recommendations_df[self.recommendations_df['learning_profile'] == profile]
                common_resources = profile_data['resource_recommendations'].str.split(' | ', expand=True).stack().value_counts().head(5)
                resource_mapping[profile] = common_resources
            
            resource_df = pd.DataFrame(resource_mapping)
            resource_df.to_excel(writer, sheet_name='Rekomendasi_Resource')
            
            # Sheet 4: Priority Students
            high_priority = self.recommendations_df[self.recommendations_df['priority_level'] == 'Tinggi']
            high_priority.to_excel(writer, sheet_name='Mahasiswa_Prioritas_Tinggi', index=False)
            
            # Sheet 5: Learning Analytics
            analytics_data = self.df_processed[[
                'visual_learner_score', 'social_learner_score', 'independent_learner_score',
                'theory_strength', 'practice_strength', 'exam_strength',
                'motivation_level', 'stress_management_need'
            ]].describe().round(3)
            analytics_data.to_excel(writer, sheet_name='Analytics_Summary')
        
        print("✅ Rekomendasi disimpan ke 'rekomendasi_personalisasi_pembelajaran.xlsx'")
    
    def run_pipeline(self, data_path):
        """Jalankan seluruh pipeline rekomendasi"""
        print("🎓 MEMULAI SISTEM REKOMENDASI PERSONALISASI PEMBELAJARAN")
        print("=" * 60)
        
        # Step 1: Load data
        if not self.load_data(data_path):
            return
        
        # Step 2: Analyze learning profiles
        self.analyze_learning_profiles()
        
        # Step 3: Cluster students
        self.cluster_students()
        
        # Step 4: Generate personalized recommendations
        recommendations = self.generate_personalized_recommendations()
        
        # Step 5: Create visualizations
        self.create_visualizations()
        
        # Step 6: Generate detailed reports
        self.generate_detailed_reports()
        
        # Step 7: Save recommendations
        self.save_recommendations()
        
        print("\n" + "="*60)
        print("✅ SISTEM REKOMENDASI PERSONALISASI PEMBELAJARAN SELESAI!")
        print("="*60)
        print(f"\n📁 OUTPUT YANG DIHASILKAN:")
        print(f"   • 📊 rekomendasi_personalisasi_pembelajaran.png - Visualisasi analisis")
        print(f"   • 📋 rekomendasi_personalisasi_pembelajaran.xlsx - Rekomendasi lengkap (5 sheets)")
        print(f"   • 🎯 {len(self.recommendations_df)} rekomendasi personalisasi dihasilkan")
        print(f"   • 👥 {len(self.df_processed['learning_profile'].unique())} profil belajar teridentifikasi")

# ===== EKSEKUSI =====
def main():
    """Fungsi utama"""
    
    # Inisialisasi sistem rekomendasi
    recommender = PersonalizedLearningRecommender(seed=42)
    
    # Jalankan pipeline
    data_file = 'dataset_mahasiswa_komprehensif.xlsx'  # Ganti dengan path file Anda
    recommender.run_pipeline(data_file)

if __name__ == "__main__":
    main()