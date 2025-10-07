import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import BayesianRidge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from textblob import TextBlob
import re
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

class StudentSatisfactionAI:
    """
    AI System untuk Analisis Kepuasan Mahasiswa dari Umpan Balik
    """
    
    def __init__(self, seed=42):
        self.seed = seed
        self.models = {}
        self.satisfaction_insights = {}
        self.feedback_analysis = {}
        
    def load_data(self, file_path):
        """Load data dengan fokus pada kepuasan mahasiswa"""
        print("🧠 AI System: Memahami data kepuasan mahasiswa...")
        try:
            self.df = pd.read_excel(file_path)
            print(f"✅ Data dipahami: {self.df.shape[0]} mahasiswa, {self.df.shape[1]} fitur")
            
            # Deteksi kolom kepuasan
            self._detect_satisfaction_columns()
            return True
            
        except Exception as e:
            print(f"❌ AI Error: {e}")
            return False
    
    def _detect_satisfaction_columns(self):
        """Deteksi kolom terkait kepuasan"""
        print("\n🔍 Mendeteksi data kepuasan...")
        
        self.satisfaction_columns = {
            'overall': [col for col in self.df.columns if 'kepuasan' in col.lower()],
            'specific': [col for col in self.df.columns if any(word in col.lower() for word in 
                        ['kepuasan_dosen', 'kepuasan_kurikulum', 'kepuasan_fasilitas', 
                         'kepuasan_administrasi', 'kepuasan_lab', 'kepuasan_perpustakaan'])],
            'feedback': [col for col in self.df.columns if 'feedback' in col.lower()],
            'recommendation': [col for col in self.df.columns if 'rekomendasi' in col.lower()]
        }
        
        print("✅ Kolom kepuasan terdeteksi:")
        for category, columns in self.satisfaction_columns.items():
            if columns:
                print(f"   • {category}: {len(columns)} kolom")
    
    def analyze_feedback_sentiment(self):
        """Analisis sentimen dari feedback teks"""
        print("\n📝 Menganalisis Sentimen Feedback...")
        
        if 'feedback_teks' not in self.df.columns:
            print("❌ Kolom 'feedback_teks' tidak ditemukan")
            return
        
        sentiments = []
        sentiment_scores = []
        
        for feedback in self.df['feedback_teks']:
            if pd.isna(feedback) or feedback == '':
                sentiments.append('Netral')
                sentiment_scores.append(0)
            else:
                # Analisis sentiment menggunakan TextBlob
                analysis = TextBlob(str(feedback))
                polarity = analysis.sentiment.polarity
                sentiment_scores.append(polarity)
                
                # Klasifikasi sentiment
                if polarity > 0.1:
                    sentiments.append('Positif')
                elif polarity < -0.1:
                    sentiments.append('Negatif')
                else:
                    sentiments.append('Netral')
        
        # Tambahkan ke dataframe
        self.df['sentiment'] = sentiments
        self.df['sentiment_score'] = sentiment_scores
        self.df['satisfaction_from_sentiment'] = (self.df['sentiment_score'] + 1) * 2.5  # Convert to 0-5 scale
        
        print("✅ Analisis sentimen selesai:")
        sentiment_counts = pd.Series(sentiments).value_counts()
        for sentiment, count in sentiment_counts.items():
            print(f"   • {sentiment}: {count} mahasiswa ({count/len(sentiments)*100:.1f}%)")
    
    def extract_feedback_keywords(self):
        """Ekstrak kata kunci dari feedback"""
        print("\n🔑 Mengekstrak Kata Kunci dari Feedback...")
        
        if 'feedback_teks' not in self.df.columns:
            return
        
        positive_keywords = {}
        negative_keywords = {}
        
        for idx, feedback in enumerate(self.df['feedback_teks']):
            if pd.isna(feedback):
                continue
                
            sentiment = self.df.loc[idx, 'sentiment']
            words = re.findall(r'\b[a-zA-Z]{4,}\b', str(feedback).lower())
            
            for word in words:
                # Filter common words
                if word in ['sangat', 'sekali', 'dengan', 'yang', 'untuk', 'dalam', 'adalah']:
                    continue
                    
                if sentiment == 'Positif':
                    positive_keywords[word] = positive_keywords.get(word, 0) + 1
                elif sentiment == 'Negatif':
                    negative_keywords[word] = negative_keywords.get(word, 0) + 1
        
        # Simpan hasil
        self.feedback_analysis['positive_keywords'] = dict(sorted(
            positive_keywords.items(), key=lambda x: x[1], reverse=True)[:20])
        self.feedback_analysis['negative_keywords'] = dict(sorted(
            negative_keywords.items(), key=lambda x: x[1], reverse=True)[:20])
        
        print("✅ Kata kunci berhasil diekstrak:")
        print(f"   • Kata positif: {len(positive_keywords)} unique words")
        print(f"   • Kata negatif: {len(negative_keywords)} unique words")
    
    def create_satisfaction_features(self):
        """Feature engineering untuk analisis kepuasan"""
        print("\n🔧 Membuat Fitur Analisis Kepuasan...")
        
        df_processed = self.df.copy()
        
        # 1. Overall Satisfaction Composite
        satisfaction_cols = [col for col in self.satisfaction_columns['specific'] 
                           if col in df_processed.columns]
        
        if satisfaction_cols:
            df_processed['satisfaction_composite'] = df_processed[satisfaction_cols].mean(axis=1)
        
        # 2. Academic vs Non-Academic Satisfaction
        academic_cols = [col for col in satisfaction_cols if any(word in col for word in 
                        ['dosen', 'kurikulum', 'evaluasi', 'ajar'])]
        facility_cols = [col for col in satisfaction_cols if any(word in col for word in 
                        ['fasilitas', 'lab', 'perpustakaan', 'ruang', 'teknologi'])]
        
        if academic_cols:
            df_processed['academic_satisfaction'] = df_processed[academic_cols].mean(axis=1)
        if facility_cols:
            df_processed['facility_satisfaction'] = df_processed[facility_cols].mean(axis=1)
        
        # 3. Satisfaction-Performance Gap
        if 'ipk' in df_processed.columns and 'satisfaction_composite' in df_processed.columns:
            df_processed['satisfaction_performance_gap'] = (
                df_processed['satisfaction_composite'] - (df_processed['ipk'] / 4.0 * 5.0)
            )
        
        # 4. Engagement-Satisfaction Score
        engagement_factors = []
        if 'motivasi_belajar' in df_processed.columns:
            engagement_factors.append(df_processed['motivasi_belajar'] / 10)
        if 'frekuensi_konsultasi_dosen' in df_processed.columns:
            engagement_factors.append(df_processed['frekuensi_konsultasi_dosen'] / 12)
        if 'penggunaan_platform_online' in df_processed.columns:
            engagement_factors.append(df_processed['penggunaan_platform_online'] / 10)
        
        if engagement_factors:
            df_processed['engagement_index'] = sum(engagement_factors) / len(engagement_factors)
        
        self.df_processed = df_processed
        print("✅ Fitur analisis kepuasan berhasil dibuat")
        
        return df_processed
    
    def initialize_satisfaction_models(self):
        """Initialize AI models untuk analisis kepuasan"""
        print("\n🤖 Inisialisasi Model AI untuk Analisis Kepuasan...")
        
        self.models = {
            'satisfaction_predictor': RandomForestRegressor(
                n_estimators=100,
                random_state=self.seed,
                max_depth=8
            ),
            'sentiment_analyzer': GradientBoostingRegressor(
                n_estimators=100,
                random_state=self.seed,
                learning_rate=0.1
            ),
            'correlation_analyzer': BayesianRidge()
        }
        
        print("✅ Model AI untuk analisis kepuasan siap")
    
    def perform_satisfaction_analysis(self):
        """Analisis kepuasan komprehensif"""
        print("\n🎯 MELAKUKAN ANALISIS KEPUASAN KOMPREHENSIF...")
        
        # 1. Basic Statistics
        self._calculate_satisfaction_stats()
        
        # 2. Correlation Analysis
        self._analyze_satisfaction_correlations()
        
        # 3. Trend Analysis
        self._analyze_satisfaction_trends()
        
        # 4. Predictive Analysis
        self._predict_satisfaction_factors()
        
        # 5. Generate Insights
        self._generate_satisfaction_insights()
    
    def _calculate_satisfaction_stats(self):
        """Hitung statistik dasar kepuasan"""
        print("\n📊 Menghitung Statistik Kepuasan...")
        
        stats = {}
        
        # Overall satisfaction
        if 'overall_satisfaction' in self.df_processed.columns:
            stats['overall'] = {
                'mean': self.df_processed['overall_satisfaction'].mean(),
                'median': self.df_processed['overall_satisfaction'].median(),
                'std': self.df_processed['overall_satisfaction'].std(),
                'min': self.df_processed['overall_satisfaction'].min(),
                'max': self.df_processed['overall_satisfaction'].max()
            }
        
        # Satisfaction by category
        satisfaction_cols = [col for col in self.satisfaction_columns['specific'] 
                           if col in self.df_processed.columns]
        
        category_stats = {}
        for col in satisfaction_cols:
            category_stats[col] = {
                'mean': self.df_processed[col].mean(),
                'std': self.df_processed[col].std()
            }
        
        stats['by_category'] = category_stats
        self.satisfaction_insights['basic_stats'] = stats
        
        print("✅ Statistik dasar dihitung")
    
    def _analyze_satisfaction_correlations(self):
        """Analisis korelasi kepuasan dengan faktor lain"""
        print("\n🔗 Menganalisis Korelasi Kepuasan...")
        
        correlation_data = {}
        
        # Target variables
        target_columns = []
        if 'overall_satisfaction' in self.df_processed.columns:
            target_columns.append('overall_satisfaction')
        if 'satisfaction_composite' in self.df_processed.columns:
            target_columns.append('satisfaction_composite')
        
        if not target_columns:
            print("❌ Tidak ada kolom target untuk analisis korelasi")
            return
        
        # Potential correlated factors
        factor_columns = [
            'ipk', 'motivasi_belajar', 'tingkat_stres', 'manajemen_waktu',
            'persentase_kehadiran', 'frekuensi_konsultasi_dosen',
            'penggunaan_platform_online', 'jumlah_organisasi'
        ]
        
        available_factors = [col for col in factor_columns if col in self.df_processed.columns]
        
        for target in target_columns:
            correlations = {}
            for factor in available_factors:
                corr = self.df_processed[target].corr(self.df_processed[factor])
                correlations[factor] = corr
            
            # Sort by absolute correlation
            sorted_correlations = dict(sorted(
                correlations.items(), 
                key=lambda x: abs(x[1]), 
                reverse=True
            ))
            
            correlation_data[target] = sorted_correlations
        
        self.satisfaction_insights['correlations'] = correlation_data
        
        print("✅ Analisis korelasi selesai")
        
        # Print top correlations
        for target, corrs in correlation_data.items():
            print(f"\n📈 Top Korelasi dengan {target}:")
            for factor, corr in list(corrs.items())[:5]:
                print(f"   • {factor}: {corr:.3f}")
    
    def _analyze_satisfaction_trends(self):
        """Analisis trend kepuasan berdasarkan berbagai faktor"""
        print("\n📈 Menganalisis Trend Kepuasan...")
        
        trends = {}
        
        # Trend by Program Studi
        if 'program_studi' in self.df_processed.columns and 'overall_satisfaction' in self.df_processed.columns:
            program_trends = self.df_processed.groupby('program_studi')['overall_satisfaction'].agg([
                'mean', 'count', 'std'
            ]).round(2)
            program_trends = program_trends.sort_values('mean', ascending=False)
            trends['by_program'] = program_trends
        
        # Trend by Semester
        if 'semester_sekarang' in self.df_processed.columns and 'overall_satisfaction' in self.df_processed.columns:
            semester_trends = self.df_processed.groupby('semester_sekarang')['overall_satisfaction'].agg([
                'mean', 'count'
            ]).round(2)
            trends['by_semester'] = semester_trends
        
        # Trend by Sentiment
        if 'sentiment' in self.df_processed.columns:
            sentiment_trends = self.df_processed.groupby('sentiment')['overall_satisfaction'].agg([
                'mean', 'count'
            ]).round(2)
            trends['by_sentiment'] = sentiment_trends
        
        self.satisfaction_insights['trends'] = trends
        print("✅ Analisis trend selesai")
    
    def _predict_satisfaction_factors(self):
        """Predict faktor yang paling mempengaruhi kepuasan"""
        print("\n🔮 Memprediksi Faktor Penentu Kepuasan...")
        
        if 'overall_satisfaction' not in self.df_processed.columns:
            print("❌ Tidak ada target untuk prediksi")
            return
        
        # Prepare features
        feature_candidates = [
            'ipk', 'motivasi_belajar', 'tingkat_stres', 'manajemen_waktu',
            'persentase_kehadiran', 'frekuensi_konsultasi_dosen',
            'penggunaan_platform_online', 'jumlah_organisasi',
            'frekuensi_perpustakaan', 'partisipasi_seminar'
        ]
        
        available_features = [f for f in feature_candidates if f in self.df_processed.columns]
        
        if len(available_features) < 3:
            print("❌ Tidak cukup fitur untuk prediksi")
            return
        
        X = self.df_processed[available_features].fillna(self.df_processed[available_features].mean())
        y = self.df_processed['overall_satisfaction']
        
        # Train model
        model = self.models['satisfaction_predictor']
        model.fit(X, y)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': available_features,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.satisfaction_insights['feature_importance'] = feature_importance
        
        print("✅ Prediksi faktor penentu selesai")
        print("\n🎯 FAKTOR PALING MEMPENGARUHI KEPUASAN:")
        for idx, row in feature_importance.head(5).iterrows():
            print(f"   • {row['feature']}: {row['importance']:.3f}")
    
    def _generate_satisfaction_insights(self):
        """Generate insights bisnis dari analisis kepuasan"""
        print("\n💡 Generate Insights Bisnis...")
        
        insights = []
        
        # Insight 1: Overall Satisfaction Level
        if 'basic_stats' in self.satisfaction_insights:
            overall_mean = self.satisfaction_insights['basic_stats']['overall']['mean']
            if overall_mean >= 8:
                insights.append("✅ Tingkat kepuasan mahasiswa SANGAT TINGGI")
            elif overall_mean >= 6:
                insights.append("📊 Tingkat kepuasan mahasiswa CUKUP BAIK")
            else:
                insights.append("⚠️ Tingkat kepuasan mahasiswa PERLU DITINGKATKAN")
        
        # Insight 2: Key Drivers
        if 'feature_importance' in self.satisfaction_insights:
            top_factors = self.satisfaction_insights['feature_importance'].head(3)
            driver_insight = "🎯 Faktor penentu kepuasan utama: " + ", ".join(top_factors['feature'].tolist())
            insights.append(driver_insight)
        
        # Insight 3: Area Improvement
        if 'basic_stats' in self.satisfaction_insights and 'by_category' in self.satisfaction_insights['basic_stats']:
            category_means = {k: v['mean'] for k, v in self.satisfaction_insights['basic_stats']['by_category'].items()}
            worst_category = min(category_means.items(), key=lambda x: x[1])
            insights.append(f"🔧 Area perlu improvement: {worst_category[0]} ({worst_category[1]:.1f}/10)")
        
        # Insight 4: Sentiment Analysis
        if 'sentiment' in self.df_processed.columns:
            sentiment_dist = self.df_processed['sentiment'].value_counts(normalize=True)
            if sentiment_dist.get('Negatif', 0) > 0.3:
                insights.append("😟 Tingkat feedback negatif TINGGI, perlu perhatian khusus")
            elif sentiment_dist.get('Positif', 0) > 0.6:
                insights.append("😊 Mayoritas mahasiswa memberikan feedback POSITIF")
        
        # Insight 5: Program Studi Performance
        if 'trends' in self.satisfaction_insights and 'by_program' in self.satisfaction_insights['trends']:
            best_program = self.satisfaction_insights['trends']['by_program'].iloc[0]
            worst_program = self.satisfaction_insights['trends']['by_program'].iloc[-1]
            insights.append(f"🏆 Program terbaik: {best_program.name} ({best_program['mean']:.1f}/10)")
            insights.append(f"📉 Program perlu perhatian: {worst_program.name} ({worst_program['mean']:.1f}/10)")
        
        self.satisfaction_insights['business_insights'] = insights
        
        print("✅ Insights bisnis berhasil digenerate")
    
    def create_satisfaction_dashboard(self):
        """Buat dashboard visual untuk analisis kepuasan"""
        print("\n📊 Membuat Dashboard Analisis Kepuasan...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('🎓 AI SATISFACTION ANALYSIS DASHBOARD', fontsize=16, fontweight='bold')
        
        # 1. Distribution of Overall Satisfaction
        if 'overall_satisfaction' in self.df_processed.columns:
            axes[0,0].hist(self.df_processed['overall_satisfaction'], bins=15, alpha=0.7, color='skyblue')
            axes[0,0].set_title('Distribusi Kepuasan Overall')
            axes[0,0].set_xlabel('Skor Kepuasan (1-10)')
            axes[0,0].set_ylabel('Jumlah Mahasiswa')
        
        # 2. Sentiment Distribution
        if 'sentiment' in self.df_processed.columns:
            sentiment_counts = self.df_processed['sentiment'].value_counts()
            axes[0,1].pie(sentiment_counts.values, labels=sentiment_counts.index, autopct='%1.1f%%',
                         colors=['#ff9999', '#ffcc99', '#99ff99'])
            axes[0,1].set_title('Distribusi Sentimen Feedback')
        
        # 3. Satisfaction by Program Studi
        if 'trends' in self.satisfaction_insights and 'by_program' in self.satisfaction_insights['trends']:
            program_data = self.satisfaction_insights['trends']['by_program'].head(8)
            axes[0,2].barh(program_data.index, program_data['mean'], color='lightgreen')
            axes[0,2].set_title('Rata-rata Kepuasan per Program Studi')
            axes[0,2].set_xlabel('Skor Kepuasan')
        
        # 4. Feature Importance
        if 'feature_importance' in self.satisfaction_insights:
            top_features = self.satisfaction_insights['feature_importance'].head(8)
            axes[1,0].barh(top_features['feature'], top_features['importance'], color='orange')
            axes[1,0].set_title('Faktor Penentu Kepuasan')
            axes[1,0].set_xlabel('Importance Score')
        
        # 5. Correlation Heatmap (simplified)
        if 'correlations' in self.satisfaction_insights and 'overall_satisfaction' in self.satisfaction_insights['correlations']:
            top_corrs = dict(list(self.satisfaction_insights['correlations']['overall_satisfaction'].items())[:6])
            features = list(top_corrs.keys())
            correlations = list(top_corrs.values())
            
            colors = ['red' if x < 0 else 'green' for x in correlations]
            axes[1,1].barh(features, correlations, color=colors)
            axes[1,1].set_title('Korelasi dengan Kepuasan Overall')
            axes[1,1].set_xlabel('Koefisien Korelasi')
        
        # 6. Satisfaction vs Performance
        if 'ipk' in self.df_processed.columns and 'overall_satisfaction' in self.df_processed.columns:
            axes[1,2].scatter(self.df_processed['ipk'], self.df_processed['overall_satisfaction'], alpha=0.6)
            axes[1,2].set_xlabel('IPK')
            axes[1,2].set_ylabel('Kepuasan Overall')
            axes[1,2].set_title('Hubungan IPK vs Kepuasan')
        
        plt.tight_layout()
        plt.savefig('satisfaction_analysis_dashboard.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Dashboard berhasil disimpan sebagai 'satisfaction_analysis_dashboard.png'")
    
    def generate_satisfaction_report(self):
        """Generate laporan analisis kepuasan lengkap"""
        print("\n" + "="*80)
        print("🎓 LAPORAN ANALISIS KEPUASAN MAHASISWA - AI SYSTEM")
        print("="*80)
        
        # Executive Summary
        print("\n📋 EXECUTIVE SUMMARY:")
        print("-" * 40)
        
        if 'business_insights' in self.satisfaction_insights:
            for insight in self.satisfaction_insights['business_insights']:
                print(f"• {insight}")
        
        # Detailed Analysis
        print("\n📊 DETAILED ANALYSIS:")
        print("-" * 40)
        
        # Overall Stats
        if 'basic_stats' in self.satisfaction_insights and 'overall' in self.satisfaction_insights['basic_stats']:
            stats = self.satisfaction_insights['basic_stats']['overall']
            print(f"📈 Statistik Kepuasan Overall:")
            print(f"   • Rata-rata: {stats['mean']:.2f}/10")
            print(f"   • Median: {stats['median']:.2f}/10") 
            print(f"   • Standar Deviasi: {stats['std']:.2f}")
            print(f"   • Range: {stats['min']:.1f} - {stats['max']:.1f}")
        
        # Sentiment Analysis
        if 'sentiment' in self.df_processed.columns:
            print(f"\n😊 ANALISIS SENTIMEN:")
            sentiment_dist = self.df_processed['sentiment'].value_counts()
            for sentiment, count in sentiment_dist.items():
                percentage = (count / len(self.df_processed)) * 100
                print(f"   • {sentiment}: {count} mahasiswa ({percentage:.1f}%)")
        
        # Top Keywords
        if 'positive_keywords' in self.feedback_analysis:
            print(f"\n🔑 KATA KUNCI POSITIF TERATAS:")
            for word, count in list(self.feedback_analysis['positive_keywords'].items())[:5]:
                print(f"   • {word}: {count} kali")
        
        if 'negative_keywords' in self.feedback_analysis:
            print(f"\n⚠️ KATA KUNCI NEGATIF TERATAS:")
            for word, count in list(self.feedback_analysis['negative_keywords'].items())[:5]:
                print(f"   • {word}: {count} kali")
        
        # Recommendations
        print(f"\n🎯 REKOMENDASI STRATEGIS:")
        print("-" * 40)
        
        recommendations = self._generate_strategic_recommendations()
        for i, recommendation in enumerate(recommendations, 1):
            print(f"{i}. {recommendation}")
    
    def _generate_strategic_recommendations(self):
        """Generate rekomendasi strategis berdasarkan analisis"""
        recommendations = []
        
        # Recommendation based on overall satisfaction
        if 'basic_stats' in self.satisfaction_insights:
            overall_mean = self.satisfaction_insights['basic_stats']['overall']['mean']
            if overall_mean < 6:
                recommendations.append("Implementasi program peningkatan kepuasan menyeluruh dengan fokus pada area prioritas")
            elif overall_mean < 7.5:
                recommendations.append("Optimasi layanan pada area dengan kepuasan rendah untuk meningkatkan skor overall")
        
        # Recommendation based on worst performing category
        if 'basic_stats' in self.satisfaction_insights and 'by_category' in self.satisfaction_insights['basic_stats']:
            category_means = {k: v['mean'] for k, v in self.satisfaction_insights['basic_stats']['by_category'].items()}
            worst_category = min(category_means.items(), key=lambda x: x[1])
            recommendations.append(f"Fokus perbaikan pada {worst_category[0]} (skor: {worst_category[1]:.1f}/10)")
        
        # Recommendation based on sentiment
        if 'sentiment' in self.df_processed.columns:
            neg_percentage = (self.df_processed['sentiment'] == 'Negatif').sum() / len(self.df_processed)
            if neg_percentage > 0.2:
                recommendations.append("Buat sistem respons cepat untuk menangani keluhan mahasiswa")
        
        # Recommendation based on program performance
        if 'trends' in self.satisfaction_insights and 'by_program' in self.satisfaction_insights['trends']:
            program_data = self.satisfaction_insights['trends']['by_program']
            if len(program_data) > 1:
                best_program = program_data.iloc[0]
                worst_program = program_data.iloc[-1]
                recommendations.append(f"Studi best practices dari {best_program.name} untuk diterapkan di {worst_program.name}")
        
        # General recommendations
        recommendations.extend([
            "Lakukan survey kepuasan berkala untuk monitoring berkelanjutan",
            "Bentuk focus group discussion dengan mahasiswa dari berbagai program studi",
            "Implementasi sistem umpan balik real-time untuk respon cepat",
            "Kembangkan program mentorship dosen-wali untuk meningkatkan engagement"
        ])
        
        return recommendations[:6]  # Return top 6 recommendations
    
    def save_satisfaction_analysis(self):
        """Simpan hasil analisis kepuasan ke Excel"""
        print("\n💾 Menyimpan Hasil Analisis Kepuasan...")
        
        try:
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            filename = f'satisfaction_analysis_report_{timestamp}.xlsx'
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                
                # Sheet 1: Data dengan Sentimen
                if hasattr(self, 'df_processed'):
                    satisfaction_cols = [col for col in self.df_processed.columns 
                                      if 'kepuasan' in col.lower() or 'sentiment' in col.lower() 
                                      or col in ['id_mahasiswa', 'nama', 'program_studi', 'ipk']]
                    available_cols = [col for col in satisfaction_cols if col in self.df_processed.columns]
                    
                    self.df_processed[available_cols].to_excel(
                        writer, sheet_name='Data_Kepuasan', index=False
                    )
                
                # Sheet 2: Insights & Statistics
                insights_data = []
                
                # Basic Stats
                if 'basic_stats' in self.satisfaction_insights:
                    insights_data.append({'Category': 'OVERALL STATISTICS', 'Metric': '', 'Value': ''})
                    for metric, value in self.satisfaction_insights['basic_stats']['overall'].items():
                        insights_data.append({'Category': 'Overall Satisfaction', 'Metric': metric, 'Value': round(value, 3)})
                
                # Correlations
                if 'correlations' in self.satisfaction_insights:
                    insights_data.append({'Category': 'TOP CORRELATIONS', 'Metric': '', 'Value': ''})
                    for factor, corr in list(self.satisfaction_insights['correlations']['overall_satisfaction'].items())[:10]:
                        insights_data.append({'Category': 'Correlation', 'Metric': factor, 'Value': round(corr, 3)})
                
                # Feature Importance
                if 'feature_importance' in self.satisfaction_insights:
                    insights_data.append({'Category': 'FEATURE IMPORTANCE', 'Metric': '', 'Value': ''})
                    for _, row in self.satisfaction_insights['feature_importance'].head(10).iterrows():
                        insights_data.append({'Category': 'Importance', 'Metric': row['feature'], 'Value': round(row['importance'], 3)})
                
                insights_df = pd.DataFrame(insights_data)
                insights_df.to_excel(writer, sheet_name='Insights_Statistics', index=False)
                
                # Sheet 3: Business Insights
                business_data = []
                if 'business_insights' in self.satisfaction_insights:
                    for insight in self.satisfaction_insights['business_insights']:
                        business_data.append({'Insight': insight})
                
                recommendations = self._generate_strategic_recommendations()
                for reco in recommendations:
                    business_data.append({'Recommendation': reco})
                
                business_df = pd.DataFrame(business_data)
                business_df.to_excel(writer, sheet_name='Business_Insights', index=False)
                
                # Sheet 4: Keyword Analysis
                keyword_data = []
                if 'positive_keywords' in self.feedback_analysis:
                    keyword_data.append({'Type': 'POSITIVE KEYWORDS', 'Word': '', 'Count': ''})
                    for word, count in list(self.feedback_analysis['positive_keywords'].items())[:20]:
                        keyword_data.append({'Type': 'Positive', 'Word': word, 'Count': count})
                
                if 'negative_keywords' in self.feedback_analysis:
                    keyword_data.append({'Type': 'NEGATIVE KEYWORDS', 'Word': '', 'Count': ''})
                    for word, count in list(self.feedback_analysis['negative_keywords'].items())[:20]:
                        keyword_data.append({'Type': 'Negative', 'Word': word, 'Count': count})
                
                keyword_df = pd.DataFrame(keyword_data)
                keyword_df.to_excel(writer, sheet_name='Keyword_Analysis', index=False)
            
            print(f"✅ Laporan analisis disimpan: {filename}")
            return filename
            
        except Exception as e:
            print(f"❌ Error menyimpan laporan: {e}")
            return None
    
    def run_complete_satisfaction_analysis(self, data_path):
        """Jalankan analisis kepuasan lengkap"""
        print("🎓 AI SATISFACTION ANALYSIS SYSTEM")
        print("=" * 50)
        
        try:
            # 1. Load Data
            if not self.load_data(data_path):
                return {'success': False, 'error': 'Gagal load data'}
            
            # 2. Sentiment Analysis
            self.analyze_feedback_sentiment()
            
            # 3. Keyword Extraction
            self.extract_feedback_keywords()
            
            # 4. Feature Engineering
            self.create_satisfaction_features()
            
            # 5. Initialize Models
            self.initialize_satisfaction_models()
            
            # 6. Comprehensive Analysis
            self.perform_satisfaction_analysis()
            
            # 7. Visualization
            self.create_satisfaction_dashboard()
            
            # 8. Reporting
            self.generate_satisfaction_report()
            
            # 9. Save Results
            excel_file = self.save_satisfaction_analysis()
            
            return {
                'success': True,
                'excel_file': excel_file,
                'insights': self.satisfaction_insights,
                'feedback_analysis': self.feedback_analysis
            }
            
        except Exception as e:
            print(f"❌ Error dalam analisis: {e}")
            import traceback
            traceback.print_exc()
            return {'success': False, 'error': str(e)}

# ===== EKSEKUSI =====
def main():
    """Jalankan analisis kepuasan mahasiswa"""
    
    # Inisialisasi AI System
    satisfaction_ai = StudentSatisfactionAI(seed=42)
    
    # Jalankan analisis
    data_file = 'dataset_mahasiswa_s1.xlsx'  # Ganti dengan file dataset Anda
    
    results = satisfaction_ai.run_complete_satisfaction_analysis(data_file)
    
    if results['success']:
        print("\n" + "="*60)
        print("✅ ANALISIS KEPUASAN MAHASISWA BERHASIL!")
        print("="*60)
        print(f"\n📁 OUTPUT YANG DIHASILKAN:")
        print(f"   • 📊 Dashboard visual: satisfaction_analysis_dashboard.png")
        print(f"   • 💾 Laporan Excel: {results['excel_file']}")
        print(f"   • 🔍 Insights bisnis lengkap")
        print(f"   • 📝 Analisis sentimen dan kata kunci")
        print(f"   • 🎯 Rekomendasi strategis")
    else:
        print(f"\n❌ ANALISIS GAGAL: {results['error']}")

if __name__ == "__main__":
    main()