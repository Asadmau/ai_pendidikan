import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from decision_support import AcademicDSS
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="AI Decision Support System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
    }
    .risk-high { color: #ff4b4b; font-weight: bold; }
    .risk-medium { color: #ffa500; font-weight: bold; }
    .risk-low { color: #00cc96; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

class StreamlitDSS:
    def __init__(self):
        self.dss = None
        self.df = None
    
    def load_data(self, uploaded_file):
        """Load data dari file upload"""
        try:
            if uploaded_file.name.endswith('.xlsx'):
                self.df = pd.read_excel(uploaded_file)
            elif uploaded_file.name.endswith('.csv'):
                self.df = pd.read_csv(uploaded_file)
            else:
                st.error("Format file tidak didukung. Harap upload file Excel (.xlsx) atau CSV (.csv)")
                return False
            
            st.success(f"✅ Data berhasil dimuat: {self.df.shape[0]} mahasiswa, {self.df.shape[1]} fitur")
            return True
        except Exception as e:
            st.error(f"❌ Error memuat data: {e}")
            return False
    
    def run_analysis(self):
        """Jalankan analisis DSS"""
        with st.spinner("🤖 AI DSS sedang menganalisis data..."):
            self.dss = AcademicDSS()
            self.dss.df = self.df
            self.dss.comprehensive_analysis()
    
    def render_sidebar(self):
        """Render sidebar untuk upload file dan kontrol"""
        st.sidebar.title("🎯 AI DSS Control Panel")
        
        # File upload
        uploaded_file = st.sidebar.file_uploader(
            "Upload Dataset Mahasiswa",
            type=['xlsx', 'csv'],
            help="Upload file Excel atau CSV yang berisi data mahasiswa"
        )
        
        if uploaded_file:
            if self.load_data(uploaded_file):
                if st.sidebar.button("🚀 Jalankan Analisis DSS", type="primary"):
                    self.run_analysis()
        
        st.sidebar.markdown("---")
        st.sidebar.info("""
        **Fitur AI DSS:**
        - 📊 Analisis Kesehatan Akademik
        - 😊 Analisis Kepuasan Mahasiswa  
        - ⚠️  Assessment Risiko Institusi
        - 💰 Optimasi Sumber Daya
        - 🎯 Rencana Strategis
        """)
    
    def render_executive_summary(self):
        """Render executive summary dashboard"""
        st.markdown('<div class="main-header">🎓 AI Decision Support System</div>', unsafe_allow_html=True)
        
        if not self.dss or not self.dss.insights:
            st.info("👆 Upload dataset dan klik 'Jalankan Analisis DSS' untuk memulai")
            return
        
        # Key Metrics Row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if 'academic_health' in self.dss.insights:
                gpa = self.dss.insights['academic_health']['overall_performance']['average_gpa']
                st.metric("📊 Rata-rata IPK", f"{gpa:.2f}")
        
        with col2:
            if 'academic_health' in self.dss.insights:
                at_risk = self.dss.insights['academic_health']['overall_performance']['academic_risk_students']
                st.metric("⚠️  Mahasiswa Berisiko", f"{at_risk}")
        
        with col3:
            if 'risk_assessment' in self.dss.insights:
                risk_level = self.dss.insights['risk_assessment']['overall_risk']['risk_level']
                risk_class = f"risk-{risk_level.lower()}"
                st.markdown(f'<div class="metric-card">🎯 <span class="{risk_class}">Tingkat Risiko: {risk_level}</span></div>', unsafe_allow_html=True)
        
        with col4:
            if 'student_satisfaction' in self.dss.insights:
                satisfaction = self.dss.insights['student_satisfaction']['overall_metrics']['average_satisfaction']
                st.metric("😊 Kepuasan Rata-rata", f"{satisfaction:.1f}/10")
    
    def render_academic_health(self):
        """Render academic health analysis"""
        st.header("📊 Kesehatan Akademik")
        
        if 'academic_health' not in self.dss.insights:
            return
        
        academic_data = self.dss.insights['academic_health']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Program Performance
            if 'program_performance' in academic_data:
                st.subheader("Performansi per Program Studi")
                program_stats = academic_data['program_performance']
                
                # Buat chart performa program
                fig, ax = plt.subplots(figsize=(10, 6))
                programs = program_stats.index
                gpa_scores = program_stats[('ipk', 'mean')]
                
                bars = ax.barh(range(len(programs)), gpa_scores, color='skyblue')
                ax.set_yticks(range(len(programs)))
                ax.set_yticklabels(programs)
                ax.set_xlabel('Rata-rata IPK')
                ax.set_title('Performansi Akademik per Program Studi')
                
                # Tambahkan nilai di bar
                for i, bar in enumerate(bars):
                    ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2, 
                           f'{gpa_scores[i]:.2f}', ha='left', va='center')
                
                st.pyplot(fig)
        
        with col2:
            # Performance Benchmarks
            if 'performance_benchmarks' in academic_data:
                st.subheader("Benchmark Performansi")
                benchmarks = academic_data['performance_benchmarks']
                
                st.metric("🏆 Program Terbaik", f"{benchmarks['best_program']} ({benchmarks['best_gpa']:.2f})")
                st.metric("📉 Program Perlu Perhatian", f"{benchmarks['worst_program']} ({benchmarks['worst_gpa']:.2f})")
                st.metric("📊 Performance Gap", f"{benchmarks['performance_gap']:.2f} points")
    
    def render_satisfaction_analysis(self):
        """Render student satisfaction analysis"""
        st.header("😊 Analisis Kepuasan Mahasiswa")
        
        if 'student_satisfaction' not in self.dss.insights:
            return
        
        satisfaction_data = self.dss.insights['student_satisfaction']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Satisfaction Scores by Category
            if 'category_scores' in satisfaction_data:
                st.subheader("Skor Kepuasan per Kategori")
                
                categories = list(satisfaction_data['category_scores'].keys())
                scores = list(satisfaction_data['category_scores'].values())
                
                # Format category names
                formatted_categories = [cat.replace('kepuasan_', '').replace('_', ' ').title() 
                                      for cat in categories]
                
                fig, ax = plt.subplots(figsize=(10, 8))
                y_pos = np.arange(len(formatted_categories))
                
                bars = ax.barh(y_pos, scores, color='lightgreen')
                ax.set_yticks(y_pos)
                ax.set_yticklabels(formatted_categories)
                ax.set_xlabel('Skor Kepuasan (1-10)')
                ax.set_title('Rata-rata Kepuasan per Kategori')
                
                # Tambahkan nilai di bar
                for i, bar in enumerate(bars):
                    ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                           f'{scores[i]:.2f}', ha='left', va='center')
                
                st.pyplot(fig)
        
        with col2:
            # Critical Areas & Strengths
            if 'critical_areas' in satisfaction_data:
                st.subheader("Area Kritis & Kekuatan")
                
                critical_areas = satisfaction_data['critical_areas']['needs_improvement']
                strengths = satisfaction_data['critical_areas']['strengths']
                
                st.markdown("#### 🚨 Area Perlu Improvement")
                for area, score in list(critical_areas.items())[:3]:
                    st.write(f"- **{area.replace('kepuasan_', '').replace('_', ' ').title()}**: {score}/10")
                
                st.markdown("#### ✅ Kekuatan")
                for area, score in list(strengths.items())[:3]:
                    st.write(f"- **{area.replace('kepuasan_', '').replace('_', ' ').title()}**: {score}/10")
    
    def render_risk_assessment(self):
        """Render risk assessment dashboard"""
        st.header("⚠️  Assessment Risiko Institusi")
        
        if 'risk_assessment' not in self.dss.insights:
            return
        
        risk_data = self.dss.insights['risk_assessment']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Overall Risk
            if 'overall_risk' in risk_data:
                overall_risk = risk_data['overall_risk']
                risk_level = overall_risk['risk_level'].lower()
                
                st.subheader("Tingkat Risiko Keseluruhan")
                
                # Risk meter visual
                risk_score = overall_risk['risk_score']
                risk_meter = st.progress(int(risk_score))
                st.write(f"**Skor Risiko:** {risk_score:.1f}/100")
                
                risk_class = f"risk-{risk_level}"
                st.markdown(f'**Level Risiko:** <span class="{risk_class}">{overall_risk["risk_level"]}</span>', unsafe_allow_html=True)
                st.write(f"**Mahasiswa Berisiko:** {overall_risk['students_at_risk']}")
        
        with col2:
            # Risk Factors
            if 'risk_factors' in risk_data:
                st.subheader("Faktor Risiko")
                risk_factors = risk_data['risk_factors']
                
                fig, ax = plt.subplots(figsize=(8, 6))
                factors = list(risk_factors.keys())
                counts = list(risk_factors.values())
                
                # Translate factor names
                factor_translation = {
                    'low_gpa': 'IPK Rendah',
                    'moderate_gpa': 'IPK Sedang', 
                    'low_attendance': 'Kehadiran Rendah',
                    'low_motivation': 'Motivasi Rendah',
                    'high_stress': 'Stres Tinggi'
                }
                
                translated_factors = [factor_translation.get(factor, factor) for factor in factors]
                
                bars = ax.bar(translated_factors, counts, color=['#ff6b6b', '#ffa500', '#ffd93d', '#a0deff', '#4facfe'])
                ax.set_ylabel('Jumlah Mahasiswa')
                ax.set_title('Distribusi Faktor Risiko')
                ax.tick_params(axis='x', rotation=45)
                
                # Tambahkan nilai di bar
                for bar, count in zip(bars, counts):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                           f'{count}', ha='center', va='bottom')
                
                st.pyplot(fig)
    
    def render_strategic_plans(self):
        """Render strategic plans and recommendations"""
        st.header("🎯 Rencana Strategis & Rekomendasi")
        
        if not self.dss.strategic_plans:
            return
        
        # Investment Priorities
        if 'investment_priorities' in self.dss.strategic_plans:
            priorities = self.dss.strategic_plans['investment_priorities']
            
            tab1, tab2, tab3 = st.tabs(["🚀 Prioritas Tinggi", "📈 Prioritas Menengah", "💡 Prioritas Rendah"])
            
            with tab1:
                st.subheader("Inisiatif Prioritas Tinggi (Aksi Segera)")
                for i, initiative in enumerate(priorities['high_priority'], 1):
                    with st.expander(f"{i}. {initiative['initiative']}"):
                        st.write(f"**Deskripsi:** {initiative['description']}")
                        st.write(f"**Dampak yang Diharapkan:** {initiative['expected_impact']}")
                        st.write(f"**Sumber Daya:** {initiative['resources_needed']}")
                        st.write(f"**Estimasi Budget:** {initiative['budget_estimate']}")
            
            with tab2:
                st.subheader("Inisiatif Prioritas Menengah (6-12 Bulan)")
                for i, initiative in enumerate(priorities['medium_priority'], 1):
                    with st.expander(f"{i}. {initiative['initiative']}"):
                        st.write(f"**Deskripsi:** {initiative['description']}")
                        st.write(f"**Dampak yang Diharapkan:** {initiative['expected_impact']}")
                        st.write(f"**Estimasi Budget:** {initiative['budget_estimate']}")
            
            with tab3:
                st.subheader("Inisiatif Prioritas Rendah")
                for i, initiative in enumerate(priorities['low_priority'], 1):
                    st.write(f"{i}. **{initiative['initiative']}** - {initiative['budget_estimate']}")
    
    def render_resource_optimization(self):
        """Render resource optimization insights"""
        st.header("💰 Optimasi Sumber Daya")
        
        if 'resource_analysis' not in self.dss.insights:
            return
        
        resource_data = self.dss.insights['resource_analysis']
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Scholarship Optimization
            if 'scholarship_optimization' in resource_data:
                st.subheader("📚 Optimasi Beasiswa")
                scholarship = resource_data['scholarship_optimization']
                
                st.metric("Penerima Beasiswa Saat Ini", scholarship['current_scholarship_recipients'])
                st.metric("Kandidat Ideal", scholarship['ideal_candidates_count'])
                st.metric("Kesenjangan Cakupan", scholarship['coverage_gap'])
                
                if scholarship['optimization_opportunity'] > 0:
                    st.success(f"🚀 Peluang Optimasi: {scholarship['optimization_opportunity']}%")
        
        with col2:
            # Facility Needs
            if 'facility_analysis' in resource_data:
                st.subheader("🏢 Analisis Fasilitas")
                facilities = resource_data['facility_analysis']
                
                if 'priority_improvements' in facilities:
                    st.write("**Fasilitas Prioritas untuk Improvement:**")
                    for facility, score in facilities['priority_improvements'].items():
                        facility_name = facility.replace('kepuasan_', '').replace('_', ' ').title()
                        st.write(f"- {facility_name}: {score}/10")
    
    def render_download_section(self):
        """Render section untuk download reports"""
        st.header("📥 Download Laporan")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("💾 Generate Excel Report", type="primary"):
                with st.spinner("Membuat laporan Excel..."):
                    try:
                        excel_file = self.dss.save_dss_report()
                        if excel_file:
                            with open(excel_file, "rb") as file:
                                st.download_button(
                                    label="📥 Download Excel Report",
                                    data=file,
                                    file_name=excel_file,
                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                                )
                    except Exception as e:
                        st.error(f"Error generating report: {e}")
        
        with col2:
            # Generate executive summary text
            if st.button("📋 Salin Executive Summary"):
                summary = self._generate_executive_summary_text()
                st.text_area("Executive Summary", summary, height=200)
    
    def _generate_executive_summary_text(self):
        """Generate executive summary text untuk copy-paste"""
        if not self.dss.insights:
            return "Data belum dianalisis"
        
        summary = "🎓 AI DECISION SUPPORT SYSTEM - EXECUTIVE SUMMARY\n\n"
        
        # Academic Health
        if 'academic_health' in self.dss.insights:
            academic = self.dss.insights['academic_health']['overall_performance']
            summary += f"📊 KESEHATAN AKADEMIK:\n"
            summary += f"• Rata-rata IPK: {academic['average_gpa']}\n"
            summary += f"• Mahasiswa Berisiko Akademik: {academic['academic_risk_students']}\n"
            summary += f"• Estimasi Tingkat Kelulusan: {academic['graduation_rate_estimate']}%\n\n"
        
        # Risk Assessment
        if 'risk_assessment' in self.dss.insights:
            risk = self.dss.insights['risk_assessment']['overall_risk']
            summary += f"⚠️  ASSESSMENT RISIKO:\n"
            summary += f"• Level Risiko: {risk['risk_level']} ({risk['risk_score']}/100)\n"
            summary += f"• Mahasiswa Membutuhkan Intervensi: {risk['students_at_risk']}\n\n"
        
        return summary
    
    def main(self):
        """Main function untuk menjalankan Streamlit app"""
        self.render_sidebar()
        
        if hasattr(self, 'df') and self.df is not None:
            self.render_executive_summary()
            
            if hasattr(self, 'dss') and self.dss.insights:
                # Buat tabs untuk berbagai analisis
                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "📊 Akademik", 
                    "😊 Kepuasan", 
                    "⚠️  Risiko", 
                    "💰 Sumber Daya",
                    "🎯 Strategis"
                ])
                
                with tab1:
                    self.render_academic_health()
                
                with tab2:
                    self.render_satisfaction_analysis()
                
                with tab3:
                    self.render_risk_assessment()
                
                with tab4:
                    self.render_resource_optimization()
                
                with tab5:
                    self.render_strategic_plans()
                    self.render_download_section()
        
        # Footer
        st.markdown("---")
        st.markdown(
            "**AI Decision Support System** • "
            "Dibangun dengan Streamlit & Python • "
            "© 2024 Lembaga Pendidikan"
        )

# Jalankan aplikasi
if __name__ == "__main__":
    app = StreamlitDSS()
    app.main()