import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class AcademicDSS:
    """
    AI Decision Support System untuk Pimpinan Lembaga Pendidikan
    Memberikan rekomendasi strategis berbasis data analytics
    """
    
    def __init__(self, seed=42):
        self.seed = seed
        self.df = None
        self.insights = {}
        self.recommendations = {}
        self.strategic_plans = {}
        
    def load_data(self, file_path):
        """Load data untuk analisis DSS dengan error handling"""
        print("🎯 AI DSS: Memuat Data Strategis...")
        try:
            self.df = pd.read_excel(file_path)
            print(f"✅ Data loaded: {self.df.shape[0]} mahasiswa, {self.df.shape[1]} fitur")
            
            # Data cleaning dan handling missing values
            self._clean_data()
            return True
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def _clean_data(self):
        """Pembersihan data dan handling missing values"""
        print("🧹 Membersihkan data...")
        
        # Handle missing values untuk kolom numerik
        numeric_columns = self.df.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if self.df[col].isnull().any():
                self.df[col] = self.df[col].fillna(self.df[col].median())
                print(f"   • Filled missing values in {col}")
        
        # Handle missing values untuk kolom kategorikal
        categorical_columns = self.df.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            if self.df[col].isnull().any():
                self.df[col] = self.df[col].fillna('Unknown')
                print(f"   • Filled missing values in {col}")
        
        print("✅ Data cleaning completed")
    
    def comprehensive_analysis(self):
        """Analisis komprehensif untuk DSS dengan error handling"""
        print("\n" + "="*60)
        print("🤖 AI DECISION SUPPORT SYSTEM - COMPREHENSIVE ANALYSIS")
        print("="*60)
        
        try:
            # 1. Academic Health Analysis
            self._analyze_academic_health()
            
            # 2. Student Satisfaction Analysis
            self._analyze_student_satisfaction()
            
            # 3. Risk Assessment & Early Warning
            self._conduct_risk_assessment()
            
            # 4. Resource Optimization Analysis
            self._analyze_resource_optimization()
            
            # 5. Strategic Planning
            self._develop_strategic_plans()
            
            # 6. Generate Executive Report
            self._generate_executive_report()
            
        except Exception as e:
            print(f"❌ Error dalam comprehensive analysis: {e}")
            raise
    
    def _analyze_academic_health(self):
        """Analisis kesehatan akademik institusi dengan error handling"""
        print("\n📊 Menganalisis Kesehatan Akademik...")
        
        academic_health = {}
        
        try:
            # Overall Academic Performance
            academic_health['overall_performance'] = {
                'average_gpa': round(self.df['ipk'].mean(), 2),
                'graduation_rate_estimate': self._estimate_graduation_rate(),
                'timely_graduation_potential': self.df['tepat_waktu'].mean() if 'tepat_waktu' in self.df.columns else 0,
                'academic_risk_students': len(self.df[self.df['ipk'] < 2.5])
            }
            
            # Program Performance Comparison
            if 'program_studi' in self.df.columns:
                program_stats = self.df.groupby('program_studi').agg({
                    'ipk': ['mean', 'std', 'count'],
                    'persentase_kehadiran': 'mean',
                    'motivasi_belajar': 'mean'
                }).round(2)
                
                academic_health['program_performance'] = program_stats
                
                # Identify best and worst performing programs
                best_program = program_stats[('ipk', 'mean')].idxmax()
                worst_program = program_stats[('ipk', 'mean')].idxmin()
                
                academic_health['performance_benchmarks'] = {
                    'best_program': best_program,
                    'best_gpa': program_stats[('ipk', 'mean')].max(),
                    'worst_program': worst_program,
                    'worst_gpa': program_stats[('ipk', 'mean')].min(),
                    'performance_gap': round(program_stats[('ipk', 'mean')].max() - program_stats[('ipk', 'mean')].min(), 2)
                }
            
            # Trend Analysis by Semester
            if 'semester_sekarang' in self.df.columns:
                semester_trends = self.df.groupby('semester_sekarang').agg({
                    'ipk': 'mean',
                    'motivasi_belajar': 'mean',
                    'tingkat_stres': 'mean'
                }).round(2)
                academic_health['semester_trends'] = semester_trends
            
            self.insights['academic_health'] = academic_health
            print("✅ Analisis kesehatan akademik selesai")
            
        except Exception as e:
            print(f"❌ Error dalam academic health analysis: {e}")
            self.insights['academic_health'] = {}
    
    def _analyze_student_satisfaction(self):
        """Analisis kepuasan mahasiswa secara mendalam dengan error handling"""
        print("\n😊 Menganalisis Kepuasan Mahasiswa...")
        
        satisfaction_analysis = {}
        
        try:
            # Overall Satisfaction Metrics
            satisfaction_cols = [col for col in self.df.columns if 'kepuasan' in col.lower()]
            
            if satisfaction_cols:
                # Pastikan semua kolom kepuasan ada numeric values
                valid_satisfaction_cols = []
                for col in satisfaction_cols:
                    if col in self.df.columns and pd.api.types.is_numeric_dtype(self.df[col]):
                        valid_satisfaction_cols.append(col)
                
                if valid_satisfaction_cols:
                    satisfaction_analysis['overall_metrics'] = {
                        'average_satisfaction': round(self.df[valid_satisfaction_cols].mean().mean(), 2),
                        'satisfaction_std': round(self.df[valid_satisfaction_cols].mean().std(), 2),
                        'high_satisfaction_students': len(self.df[self.df[valid_satisfaction_cols].mean(axis=1) > 7]),
                        'low_satisfaction_students': len(self.df[self.df[valid_satisfaction_cols].mean(axis=1) < 5])
                    }
                    
                    # Satisfaction by Category
                    category_scores = {}
                    for col in valid_satisfaction_cols:
                        category_scores[col] = round(self.df[col].mean(), 2)
                    
                    satisfaction_analysis['category_scores'] = dict(sorted(
                        category_scores.items(), key=lambda x: x[1]
                    ))
                    
                    # Identify Critical Areas
                    worst_areas = dict(sorted(category_scores.items(), key=lambda x: x[1])[:3])
                    best_areas = dict(sorted(category_scores.items(), key=lambda x: x[1], reverse=True)[:3])
                    
                    satisfaction_analysis['critical_areas'] = {
                        'needs_improvement': worst_areas,
                        'strengths': best_areas
                    }
            
            # Satisfaction vs Performance Correlation
            if 'ipk' in self.df.columns and satisfaction_cols:
                satisfaction_vs_performance = {}
                for col in satisfaction_cols:
                    if col in self.df.columns and pd.api.types.is_numeric_dtype(self.df[col]):
                        correlation = self.df['ipk'].corr(self.df[col])
                        if not pd.isna(correlation):  # Handle NaN correlation
                            satisfaction_vs_performance[col] = round(correlation, 3)
                
                satisfaction_analysis['satisfaction_performance_correlation'] = dict(sorted(
                    satisfaction_vs_performance.items(), key=lambda x: abs(x[1]), reverse=True
                ))
            
            self.insights['student_satisfaction'] = satisfaction_analysis
            print("✅ Analisis kepuasan mahasiswa selesai")
            
        except Exception as e:
            print(f"❌ Error dalam satisfaction analysis: {e}")
            self.insights['student_satisfaction'] = {}
    
    def _conduct_risk_assessment(self):
        """Assessment risiko institusional dengan error handling"""
        print("\n⚠️  Melakukan Assessment Risiko...")
        
        risk_assessment = {}
        
        try:
            # Academic Risk Factors
            risk_factors = {}
            
            if 'ipk' in self.df.columns:
                risk_factors['low_gpa'] = len(self.df[self.df['ipk'] < 2.0])
                risk_factors['moderate_gpa'] = len(self.df[(self.df['ipk'] >= 2.0) & (self.df['ipk'] < 2.5)])
            
            if 'persentase_kehadiran' in self.df.columns:
                risk_factors['low_attendance'] = len(self.df[self.df['persentase_kehadiran'] < 70])
            
            if 'motivasi_belajar' in self.df.columns:
                risk_factors['low_motivation'] = len(self.df[self.df['motivasi_belajar'] < 5])
            
            if 'tingkat_stres' in self.df.columns:
                risk_factors['high_stress'] = len(self.df[self.df['tingkat_stres'] > 7])
            
            risk_assessment['risk_factors'] = risk_factors
            
            # Overall Risk Level Calculation
            total_students = len(self.df)
            if total_students > 0:
                risk_score = (
                    (risk_factors.get('low_gpa', 0) * 0.3 +
                     risk_factors.get('low_attendance', 0) * 0.25 +
                     risk_factors.get('low_motivation', 0) * 0.25 +
                     risk_factors.get('high_stress', 0) * 0.2) / total_students
                ) * 100
                
                if risk_score < 10:
                    risk_level = "LOW"
                elif risk_score < 25:
                    risk_level = "MODERATE"
                elif risk_score < 40:
                    risk_level = "HIGH"
                else:
                    risk_level = "CRITICAL"
                
                risk_assessment['overall_risk'] = {
                    'risk_score': round(risk_score, 2),
                    'risk_level': risk_level,
                    'students_at_risk': sum(risk_factors.values())
                }
            
            # Program-wise Risk Analysis
            if 'program_studi' in self.df.columns:
                program_risks = {}
                for program in self.df['program_studi'].unique():
                    program_data = self.df[self.df['program_studi'] == program]
                    program_risk_count = len(program_data[
                        (program_data['ipk'] < 2.5) | 
                        (program_data['persentase_kehadiran'] < 70) |
                        (program_data['motivasi_belajar'] < 5)
                    ])
                    program_risks[program] = {
                        'at_risk_count': program_risk_count,
                        'risk_percentage': round((program_risk_count / len(program_data)) * 100, 2) if len(program_data) > 0 else 0
                    }
                
                risk_assessment['program_risks'] = program_risks
            
            self.insights['risk_assessment'] = risk_assessment
            print("✅ Assessment risiko selesai")
            
        except Exception as e:
            print(f"❌ Error dalam risk assessment: {e}")
            self.insights['risk_assessment'] = {}
    
    def _analyze_resource_optimization(self):
        """Analisis optimasi sumber daya dengan error handling"""
        print("\n💰 Menganalisis Optimasi Sumber Daya...")
        
        resource_analysis = {}
        
        try:
            # Scholarship Optimization
            if 'beasiswa' in self.df.columns and 'ipk' in self.df.columns and 'penghasilan_ortu' in self.df.columns:
                scholarship_analysis = self._analyze_scholarship_allocation()
                resource_analysis['scholarship_optimization'] = scholarship_analysis
            
            # Facility Utilization
            if any('kepuasan' in col for col in self.df.columns if 'fasilitas' in col or 'lab' in col):
                facility_analysis = self._analyze_facility_needs()
                resource_analysis['facility_analysis'] = facility_analysis
            
            # Staff Allocation
            staff_analysis = self._analyze_staffing_needs()
            resource_analysis['staff_allocation'] = staff_analysis
            
            # Program ROI Analysis
            program_roi = self._analyze_program_roi()
            resource_analysis['program_roi'] = program_roi
            
            self.insights['resource_analysis'] = resource_analysis
            print("✅ Analisis optimasi sumber daya selesai")
            
        except Exception as e:
            print(f"❌ Error dalam resource analysis: {e}")
            self.insights['resource_analysis'] = {}
    
    def _analyze_scholarship_allocation(self):
        """Analisis optimasi alokasi beasiswa dengan error handling"""
        try:
            current_scholarship = len(self.df[self.df['beasiswa'] != 'Tidak']) if 'beasiswa' in self.df.columns else 0
            
            # Ideal targeting: low income + high performance
            ideal_candidates = self.df[
                (self.df['penghasilan_ortu'].isin(['< 3 juta', '3-5 juta'])) &
                (self.df['ipk'] > 3.0)
            ] if 'penghasilan_ortu' in self.df.columns and 'ipk' in self.df.columns else pd.DataFrame()
            
            current_coverage = len(self.df[
                (self.df['beasiswa'] != 'Tidak') & 
                (self.df['penghasilan_ortu'].isin(['< 3 juta', '3-5 juta'])) &
                (self.df['ipk'] > 3.0)
            ]) if all(col in self.df.columns for col in ['beasiswa', 'penghasilan_ortu', 'ipk']) else 0
            
            return {
                'current_scholarship_recipients': current_scholarship,
                'ideal_candidates_count': len(ideal_candidates),
                'current_coverage': current_coverage,
                'coverage_gap': len(ideal_candidates) - current_coverage,
                'optimization_opportunity': round((len(ideal_candidates) - current_coverage) / len(ideal_candidates) * 100, 2) if len(ideal_candidates) > 0 else 0
            }
        except Exception as e:
            print(f"❌ Error dalam scholarship analysis: {e}")
            return {}
    
    def _analyze_facility_needs(self):
        """Analisis kebutuhan fasilitas dengan error handling"""
        try:
            facility_cols = [col for col in self.df.columns if any(word in col for word in 
                            ['fasilitas', 'lab', 'perpustakaan', 'ruang_kelas'])]
            
            if not facility_cols:
                return {}
            
            facility_scores = {}
            for col in facility_cols:
                if col in self.df.columns and pd.api.types.is_numeric_dtype(self.df[col]):
                    facility_scores[col] = round(self.df[col].mean(), 2)
            
            # Priority facilities (lowest scores)
            priority_facilities = dict(sorted(facility_scores.items(), key=lambda x: x[1])[:3])
            
            return {
                'facility_scores': facility_scores,
                'priority_improvements': priority_facilities,
                'critical_facilities': [fac for fac, score in priority_facilities.items() if score < 6]
            }
        except Exception as e:
            print(f"❌ Error dalam facility analysis: {e}")
            return {}
    
    def _analyze_staffing_needs(self):
        """Analisis kebutuhan staf dan dosen dengan error handling"""
        staffing_needs = {}
        
        try:
            # Based on student satisfaction with teaching staff
            if 'kepuasan_dosen' in self.df.columns and pd.api.types.is_numeric_dtype(self.df['kepuasan_dosen']):
                teaching_satisfaction = self.df['kepuasan_dosen'].mean()
                if teaching_satisfaction < 6:
                    staffing_needs['teaching_staff'] = {
                        'current_level': 'INADEQUATE',
                        'recommendation': 'Increase teaching staff and provide training',
                        'priority': 'HIGH'
                    }
                elif teaching_satisfaction < 7.5:
                    staffing_needs['teaching_staff'] = {
                        'current_level': 'ADEQUATE',
                        'recommendation': 'Maintain current level with quality improvement',
                        'priority': 'MEDIUM'
                    }
                else:
                    staffing_needs['teaching_staff'] = {
                        'current_level': 'EXCELLENT',
                        'recommendation': 'Maintain current excellence',
                        'priority': 'LOW'
                    }
            
            # Based on consultation frequency
            if 'frekuensi_konsultasi_dosen' in self.df.columns and pd.api.types.is_numeric_dtype(self.df['frekuensi_konsultasi_dosen']):
                avg_consultation = self.df['frekuensi_konsultasi_dosen'].mean()
                if avg_consultation < 3:
                    staffing_needs['advisor_availability'] = {
                        'current_level': 'INSUFFICIENT',
                        'recommendation': 'Increase advisor availability',
                        'priority': 'HIGH'
                    }
            
            return staffing_needs
        except Exception as e:
            print(f"❌ Error dalam staffing analysis: {e}")
            return {}
    
    def _analyze_program_roi(self):
        """Analisis Return on Investment per program studi dengan error handling"""
        if 'program_studi' not in self.df.columns:
            return {}
        
        program_roi = {}
        
        try:
            for program in self.df['program_studi'].unique():
                program_data = self.df[self.df['program_studi'] == program]
                
                # Simple ROI calculation based on performance and satisfaction
                performance_score = program_data['ipk'].mean() / 4.0 if 'ipk' in program_data.columns else 0
                satisfaction_score = 0
                
                satisfaction_cols = [col for col in program_data.columns if 'kepuasan' in col.lower() and pd.api.types.is_numeric_dtype(program_data[col])]
                if satisfaction_cols:
                    satisfaction_score = program_data[satisfaction_cols].mean().mean() / 10
                
                engagement_score = 0
                if 'motivasi_belajar' in program_data.columns and pd.api.types.is_numeric_dtype(program_data['motivasi_belajar']):
                    engagement_score = program_data['motivasi_belajar'].mean() / 10
                
                roi_score = (performance_score * 0.4 + satisfaction_score * 0.35 + engagement_score * 0.25) * 100
                
                program_roi[program] = {
                    'roi_score': round(roi_score, 2),
                    'student_count': len(program_data),
                    'performance_tier': 'HIGH' if roi_score > 70 else 'MEDIUM' if roi_score > 50 else 'LOW'
                }
            
            return dict(sorted(program_roi.items(), key=lambda x: x[1]['roi_score'], reverse=True))
        except Exception as e:
            print(f"❌ Error dalam program ROI analysis: {e}")
            return {}
    
    def _develop_strategic_plans(self):
        """Mengembangkan rencana strategis dengan error handling"""
        print("\n🎯 Mengembangkan Rencana Strategis...")
        
        strategic_plans = {}
        
        try:
            # 1. Academic Improvement Plan
            strategic_plans['academic_improvement'] = self._create_academic_improvement_plan()
            
            # 2. Student Satisfaction Enhancement
            strategic_plans['satisfaction_enhancement'] = self._create_satisfaction_enhancement_plan()
            
            # 3. Risk Mitigation Strategy
            strategic_plans['risk_mitigation'] = self._create_risk_mitigation_plan()
            
            # 4. Resource Optimization Strategy
            strategic_plans['resource_optimization'] = self._create_resource_optimization_plan()
            
            # 5. Strategic Investment Priorities
            strategic_plans['investment_priorities'] = self._create_investment_priorities()
            
            self.strategic_plans = strategic_plans
            print("✅ Rencana strategis dikembangkan")
            
        except Exception as e:
            print(f"❌ Error dalam strategic planning: {e}")
            self.strategic_plans = {}
    
    def _create_academic_improvement_plan(self):
        """Rencana peningkatan akademik dengan error handling"""
        plan = {
            'title': 'Academic Excellence Enhancement Plan',
            'timeline': '6-12 months',
            'initiatives': []
        }
        
        try:
            if 'academic_health' in self.insights:
                academic_data = self.insights['academic_health']
                
                # Target worst performing program
                if 'performance_benchmarks' in academic_data:
                    worst_program = academic_data['performance_benchmarks']['worst_program']
                    plan['initiatives'].append({
                        'initiative': f'Academic Support Program for {worst_program}',
                        'description': f'Targeted tutoring and mentoring for {worst_program} students',
                        'expected_impact': f'Increase GPA by 0.3 points in {worst_program}',
                        'resources_needed': 'Dedicated tutors, learning materials',
                        'budget_estimate': 'Medium'
                    })
                
                # General academic support
                at_risk_count = academic_data['overall_performance']['academic_risk_students']
                if at_risk_count > 0:
                    plan['initiatives'].append({
                        'initiative': 'Comprehensive Academic Support Center',
                        'description': f'Centralized support for {at_risk_count} at-risk students',
                        'expected_impact': 'Reduce dropout rate by 15%',
                        'resources_needed': 'Academic advisors, online resources',
                        'budget_estimate': 'High'
                    })
            
            return plan
        except Exception as e:
            print(f"❌ Error creating academic plan: {e}")
            return plan
    
    def _create_satisfaction_enhancement_plan(self):
        """Rencana peningkatan kepuasan mahasiswa dengan error handling"""
        plan = {
            'title': 'Student Satisfaction Enhancement Plan',
            'timeline': '3-9 months',
            'initiatives': []
        }
        
        try:
            if 'student_satisfaction' in self.insights:
                satisfaction_data = self.insights['student_satisfaction']
                
                if 'critical_areas' in satisfaction_data:
                    worst_areas = satisfaction_data['critical_areas']['needs_improvement']
                    
                    for area, score in worst_areas.items():
                        if score < 6:  # Critical areas
                            plan['initiatives'].append({
                                'initiative': f'{area.replace("_", " ").title()} Improvement Program',
                                'description': f'Address critical issues in {area}',
                                'expected_impact': f'Increase {area} score from {score} to {score + 2}',
                                'resources_needed': 'Task force, improvement budget',
                                'budget_estimate': 'Medium to High'
                            })
            
            return plan
        except Exception as e:
            print(f"❌ Error creating satisfaction plan: {e}")
            return plan
    
    def _create_risk_mitigation_plan(self):
        """Rencana mitigasi risiko dengan error handling"""
        plan = {
            'title': 'Student Risk Mitigation Plan',
            'timeline': 'Immediate - 6 months',
            'initiatives': []
        }
        
        try:
            if 'risk_assessment' in self.insights:
                risk_data = self.insights['risk_assessment']
                
                if risk_data['overall_risk']['risk_level'] in ['HIGH', 'CRITICAL']:
                    plan['initiatives'].append({
                        'initiative': 'Early Warning and Intervention System',
                        'description': 'Proactive identification and support for at-risk students',
                        'expected_impact': 'Reduce at-risk population by 25%',
                        'resources_needed': 'Monitoring system, intervention team',
                        'budget_estimate': 'Medium'
                    })
                
                if 'program_risks' in risk_data:
                    high_risk_programs = [prog for prog, data in risk_data['program_risks'].items() 
                                        if data['risk_percentage'] > 30]
                    
                    for program in high_risk_programs:
                        plan['initiatives'].append({
                            'initiative': f'Targeted Support for {program}',
                            'description': f'Specialized intervention for high-risk students in {program}',
                            'expected_impact': f'Reduce risk percentage in {program} by 15%',
                            'resources_needed': 'Program-specific resources',
                            'budget_estimate': 'Medium'
                        })
            
            return plan
        except Exception as e:
            print(f"❌ Error creating risk mitigation plan: {e}")
            return plan
    
    def _create_resource_optimization_plan(self):
        """Rencana optimasi sumber daya dengan error handling"""
        plan = {
            'title': 'Resource Optimization and Allocation Plan',
            'timeline': '3-12 months',
            'initiatives': []
        }
        
        try:
            if 'resource_analysis' in self.insights:
                resource_data = self.insights['resource_analysis']
                
                # Scholarship optimization
                if 'scholarship_optimization' in resource_data:
                    scholarship_data = resource_data['scholarship_optimization']
                    if scholarship_data['coverage_gap'] > 0:
                        plan['initiatives'].append({
                            'initiative': 'Scholarship Allocation Optimization',
                            'description': f'Redirect scholarships to cover {scholarship_data["coverage_gap"]} eligible students',
                            'expected_impact': 'Improve scholarship effectiveness by 30%',
                            'resources_needed': 'Review committee, allocation system',
                            'budget_estimate': 'Low (reallocation)'
                        })
                
                # Facility improvements
                if 'facility_analysis' in resource_data:
                    facility_data = resource_data['facility_analysis']
                    if 'critical_facilities' in facility_data and facility_data['critical_facilities']:
                        for facility in facility_data['critical_facilities']:
                            plan['initiatives'].append({
                                'initiative': f'{facility.replace("_", " ").title()} Upgrade',
                                'description': f'Critical improvement for {facility}',
                                'expected_impact': 'Significant satisfaction improvement',
                                'resources_needed': 'Facility upgrade budget',
                                'budget_estimate': 'High'
                            })
            
            return plan
        except Exception as e:
            print(f"❌ Error creating resource optimization plan: {e}")
            return plan
    
    def _create_investment_priorities(self):
        """Prioritas investasi strategis dengan error handling"""
        priorities = {
            'high_priority': [],
            'medium_priority': [],
            'low_priority': []
        }
        
        try:
            # Analyze all strategic plans to determine investment priorities
            all_initiatives = []
            for plan_name, plan in self.strategic_plans.items():
                for initiative in plan.get('initiatives', []):
                    all_initiatives.append(initiative)
            
            # Simple prioritization based on impact and resources
            for initiative in all_initiatives:
                budget = initiative.get('budget_estimate', '').lower()
                impact_keywords = ['critical', 'significant', 'high', 'reduce', 'increase']
                
                impact_level = 'medium'
                if any(keyword in initiative.get('expected_impact', '').lower() for keyword in impact_keywords):
                    impact_level = 'high'
                
                if impact_level == 'high' and budget in ['low', 'medium']:
                    priorities['high_priority'].append(initiative)
                elif impact_level == 'high' and budget == 'high':
                    priorities['medium_priority'].append(initiative)
                else:
                    priorities['low_priority'].append(initiative)
            
            return priorities
        except Exception as e:
            print(f"❌ Error creating investment priorities: {e}")
            return priorities
    
    def _estimate_graduation_rate(self):
        """Estimasi tingkat kelulusan dengan error handling"""
        try:
            if 'status_akademik' in self.df.columns:
                graduated = len(self.df[self.df['status_akademik'] == 'Lulus'])
                return round((graduated / len(self.df)) * 100, 2) if len(self.df) > 0 else 0
            return 0
        except:
            return 0
    
    def _generate_executive_report(self):
        """Generate laporan eksekutif untuk pimpinan dengan error handling"""
        print("\n" + "="*80)
        print("🎓 AI DECISION SUPPORT SYSTEM - EXECUTIVE REPORT")
        print("="*80)
        
        try:
            # Executive Summary
            print("\n📋 EXECUTIVE SUMMARY")
            print("-" * 40)
            
            # Key Metrics
            if 'academic_health' in self.insights:
                academic_data = self.insights['academic_health']['overall_performance']
                print(f"📊 Academic Health:")
                print(f"   • Average GPA: {academic_data['average_gpa']}")
                print(f"   • Students at Academic Risk: {academic_data['academic_risk_students']}")
                print(f"   • Estimated Graduation Rate: {academic_data['graduation_rate_estimate']}%")
            
            if 'risk_assessment' in self.insights:
                risk_data = self.insights['risk_assessment']['overall_risk']
                print(f"⚠️  Institutional Risk Level: {risk_data['risk_level']} ({risk_data['risk_score']}/100)")
                print(f"   • Students Requiring Intervention: {risk_data['students_at_risk']}")
            
            # Strategic Recommendations
            print(f"\n🎯 STRATEGIC RECOMMENDATIONS")
            print("-" * 40)
            
            if 'investment_priorities' in self.strategic_plans:
                priorities = self.strategic_plans['investment_priorities']
                
                print(f"\n🚀 HIGH PRIORITY INITIATIVES (Immediate Action Required):")
                for i, initiative in enumerate(priorities['high_priority'][:3], 1):
                    print(f"   {i}. {initiative['initiative']}")
                    print(f"      📝 {initiative['description']}")
                    print(f"      💰 Budget: {initiative['budget_estimate']}")
                    print(f"      📈 Expected: {initiative['expected_impact']}")
                
                print(f"\n📈 MEDIUM PRIORITY INITIATIVES (6-12 Month Timeline):")
                for i, initiative in enumerate(priorities['medium_priority'][:2], 1):
                    print(f"   {i}. {initiative['initiative']}")
            
            # Resource Implications
            print(f"\n💰 RESOURCE IMPLICATIONS")
            print("-" * 40)
            
            total_initiatives = sum(len(prio) for prio in self.strategic_plans['investment_priorities'].values()) if 'investment_priorities' in self.strategic_plans else 0
            high_priority_count = len(self.strategic_plans['investment_priorities']['high_priority']) if 'investment_priorities' in self.strategic_plans else 0
            
            print(f"   • Total Strategic Initiatives: {total_initiatives}")
            print(f"   • High Priority Actions: {high_priority_count}")
            print(f"   • Recommended Implementation: Phased approach over 12-18 months")
            
            # Success Metrics
            print(f"\n📈 SUCCESS METRICS & KPI TARGETS")
            print("-" * 40)
            
            targets = [
                "Increase overall student satisfaction by 15% within 12 months",
                "Reduce academic risk students by 25% within 6 months",
                "Improve worst-performing program GPA by 0.3 points",
                "Optimize scholarship allocation to cover 95% of eligible students"
            ]
            
            for target in targets:
                print(f"   • {target}")
                
        except Exception as e:
            print(f"❌ Error generating executive report: {e}")
    
    def generate_dss_dashboard(self):
        """Generate visual dashboard untuk DSS dengan comprehensive error handling"""
        print("\n📊 Generating DSS Executive Dashboard...")
        
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('AI Decision Support System - Executive Dashboard', fontsize=16, fontweight='bold')
            
            # 1. Academic Performance by Program
            if 'program_studi' in self.df.columns and 'ipk' in self.df.columns:
                try:
                    program_gpa = self.df.groupby('program_studi')['ipk'].mean().sort_values()
                    if len(program_gpa) > 0:
                        axes[0,0].barh(range(len(program_gpa)), program_gpa.values)
                        axes[0,0].set_yticks(range(len(program_gpa)))
                        axes[0,0].set_yticklabels(program_gpa.index)
                        axes[0,0].set_title('Average GPA by Program Studi')
                        axes[0,0].set_xlabel('GPA')
                    else:
                        axes[0,0].text(0.5, 0.5, 'No data available', ha='center', va='center')
                        axes[0,0].set_title('Academic Performance')
                except Exception as e:
                    axes[0,0].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
                    axes[0,0].set_title('Academic Performance - Error')
            
            # 2. Risk Distribution
            if 'risk_assessment' in self.insights:
                try:
                    risk_data = self.insights['risk_assessment']
                    if 'risk_factors' in risk_data and risk_data['risk_factors']:
                        risk_factors = risk_data['risk_factors']
                        axes[0,1].bar(list(risk_factors.keys()), list(risk_factors.values()))
                        axes[0,1].set_title('Student Risk Factors Distribution')
                        axes[0,1].tick_params(axis='x', rotation=45)
                    else:
                        axes[0,1].text(0.5, 0.5, 'No risk data available', ha='center', va='center')
                        axes[0,1].set_title('Risk Distribution')
                except Exception as e:
                    axes[0,1].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
                    axes[0,1].set_title('Risk Distribution - Error')
            
            # 3. Satisfaction Scores
            if 'student_satisfaction' in self.insights:
                try:
                    satisfaction_data = self.insights['student_satisfaction']
                    if 'category_scores' in satisfaction_data and satisfaction_data['category_scores']:
                        categories = list(satisfaction_data['category_scores'].keys())
                        scores = list(satisfaction_data['category_scores'].values())
                        axes[1,0].barh(range(len(categories)), scores)
                        axes[1,0].set_yticks(range(len(categories)))
                        axes[1,0].set_yticklabels([c.replace('kepuasan_', '').replace('_', ' ').title() for c in categories])
                        axes[1,0].set_title('Average Satisfaction Scores by Category')
                        axes[1,0].set_xlabel('Satisfaction Score (1-10)')
                    else:
                        axes[1,0].text(0.5, 0.5, 'No satisfaction data available', ha='center', va='center')
                        axes[1,0].set_title('Satisfaction Scores')
                except Exception as e:
                    axes[1,0].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
                    axes[1,0].set_title('Satisfaction Scores - Error')
            
            # 4. Strategic Initiatives Priority - FIXED ERROR HANDLING
            if 'investment_priorities' in self.strategic_plans:
                try:
                    priorities = self.strategic_plans['investment_priorities']
                    
                    # FIX: Handle NaN values and ensure valid data
                    priority_counts = [
                        len(priorities.get('high_priority', [])), 
                        len(priorities.get('medium_priority', [])), 
                        len(priorities.get('low_priority', []))
                    ]
                    
                    # FIX: Check if all counts are valid numbers and not all zero
                    if all(isinstance(count, (int, float)) and not np.isnan(count) for count in priority_counts):
                        if sum(priority_counts) > 0:  # Only plot if there are initiatives
                            axes[1,1].pie(priority_counts, labels=['High', 'Medium', 'Low'], autopct='%1.1f%%',
                                         colors=['#ff6b6b', '#ffd93d', '#6bcf7f'])
                            axes[1,1].set_title('Strategic Initiatives by Priority Level')
                        else:
                            axes[1,1].text(0.5, 0.5, 'No strategic initiatives', ha='center', va='center')
                            axes[1,1].set_title('Strategic Initiatives')
                    else:
                        axes[1,1].text(0.5, 0.5, 'Invalid priority data', ha='center', va='center')
                        axes[1,1].set_title('Strategic Initiatives - Data Error')
                        
                except Exception as e:
                    axes[1,1].text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center')
                    axes[1,1].set_title('Strategic Initiatives - Error')
            else:
                axes[1,1].text(0.5, 0.5, 'No strategic plans available', ha='center', va='center')
                axes[1,1].set_title('Strategic Initiatives')
            
            plt.tight_layout()
            plt.savefig('dss_executive_dashboard.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print("✅ DSS Executive Dashboard saved as 'dss_executive_dashboard.png'")
            
        except Exception as e:
            print(f"❌ Error generating dashboard: {e}")
            # Create a simple error dashboard
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.text(0.5, 0.5, f'Dashboard Error: {str(e)}', ha='center', va='center', fontsize=12)
            ax.set_title('DSS Executive Dashboard - Error')
            plt.savefig('dss_executive_dashboard_error.png', dpi=300, bbox_inches='tight')
            plt.close()
    
    def save_dss_report(self):
        """Simpan laporan DSS lengkap ke Excel dengan error handling"""
        print("\n💾 Saving Comprehensive DSS Report...")
        
        try:
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            filename = f'dss_comprehensive_report_{timestamp}.xlsx'
            
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                
                # Sheet 1: Executive Summary
                exec_summary = self._create_executive_summary_sheet()
                exec_summary.to_excel(writer, sheet_name='Executive_Summary', index=False)
                
                # Sheet 2: Strategic Plans
                strategic_data = []
                for plan_name, plan in self.strategic_plans.items():
                    strategic_data.append({'Strategic Area': plan_name.upper(), '': ''})
                    for initiative in plan.get('initiatives', []):
                        strategic_data.append({
                            'Initiative': initiative['initiative'],
                            'Description': initiative['description'],
                            'Expected Impact': initiative['expected_impact'],
                            'Resources': initiative['resources_needed'],
                            'Budget': initiative['budget_estimate']
                        })
                    strategic_data.append({'': '', '': '', '': '', '': '', '': ''})
                
                pd.DataFrame(strategic_data).to_excel(writer, sheet_name='Strategic_Plans', index=False)
                
                # Sheet 3: Investment Priorities
                priority_data = []
                priorities = self.strategic_plans.get('investment_priorities', {})
                for level, initiatives in priorities.items():
                    priority_data.append({'Priority Level': level.upper(), '': ''})
                    for initiative in initiatives:
                        priority_data.append({
                            'Initiative': initiative['initiative'],
                            'Timeline': 'Immediate' if level == 'high_priority' else '6-12 months',
                            'Budget Impact': initiative['budget_estimate']
                        })
                
                pd.DataFrame(priority_data).to_excel(writer, sheet_name='Investment_Priorities', index=False)
                
                # Sheet 4: Detailed Analysis
                analysis_data = []
                for insight_category, insights in self.insights.items():
                    analysis_data.append({'Analysis Category': insight_category.upper(), '': ''})
                    # Add detailed metrics here based on insight category
                
                pd.DataFrame(analysis_data).to_excel(writer, sheet_name='Detailed_Analysis', index=False)
            
            print(f"✅ Comprehensive DSS Report saved: {filename}")
            return filename
            
        except Exception as e:
            print(f"❌ Error saving DSS report: {e}")
            return None
    
    def _create_executive_summary_sheet(self):
        """Buat sheet executive summary dengan error handling"""
        summary_data = []
        
        try:
            # Institutional Overview
            summary_data.append({'Section': 'INSTITUTIONAL OVERVIEW', 'Metric': '', 'Value': '', 'Recommendation': ''})
            
            if 'academic_health' in self.insights:
                academic_data = self.insights['academic_health']['overall_performance']
                summary_data.append({'Section': 'Academic Health', 'Metric': 'Average GPA', 
                                   'Value': academic_data['average_gpa'], 
                                   'Recommendation': 'Maintain excellence'})
            
            # Risk Assessment
            if 'risk_assessment' in self.insights:
                risk_data = self.insights['risk_assessment']['overall_risk']
                summary_data.append({'Section': 'Risk Assessment', 'Metric': 'Overall Risk Level', 
                                   'Value': risk_data['risk_level'], 
                                   'Recommendation': 'Implement mitigation plan'})
            
            # Strategic Priorities
            summary_data.append({'Section': 'STRATEGIC PRIORITIES', 'Metric': '', 'Value': '', 'Recommendation': ''})
            if 'investment_priorities' in self.strategic_plans:
                high_priority_count = len(self.strategic_plans['investment_priorities']['high_priority'])
                summary_data.append({'Section': 'Action Items', 'Metric': 'High Priority Initiatives', 
                                   'Value': high_priority_count, 
                                   'Recommendation': 'Immediate execution required'})
            
            return pd.DataFrame(summary_data)
        except Exception as e:
            print(f"❌ Error creating executive summary: {e}")
            return pd.DataFrame([{'Section': 'Error', 'Metric': 'Data processing failed', 'Value': str(e), 'Recommendation': 'Check data quality'}])
    
    def run_complete_dss_analysis(self, data_path):
        """Jalankan analisis DSS lengkap dengan comprehensive error handling"""
        print("🎯 AI DECISION SUPPORT SYSTEM - COMPREHENSIVE ANALYSIS")
        print("=" * 60)
        
        try:
            # Load Data
            if not self.load_data(data_path):
                return {'success': False, 'error': 'Failed to load data'}
            
            # Comprehensive Analysis
            self.comprehensive_analysis()
            
            # Generate Dashboard
            self.generate_dss_dashboard()
            
            # Save Report
            excel_file = self.save_dss_report()
            
            return {
                'success': True,
                'excel_file': excel_file,
                'insights': self.insights,
                'strategic_plans': self.strategic_plans
            }
            
        except Exception as e:
            print(f"❌ DSS Analysis Error: {e}")
            import traceback
            traceback.print_exc()
            return {'success': False, 'error': str(e)}

# ===== EKSEKUSI =====
def main():
    """Jalankan AI Decision Support System"""
    
    # Inisialisasi DSS
    dss = AcademicDSS(seed=42)
    
    # Jalankan analisis lengkap
    data_file = 'dataset_mahasiswa_s1.xlsx'  # Ganti dengan file dataset
    
    results = dss.run_complete_dss_analysis(data_file)
    
    if results['success']:
        print("\n" + "="*60)
        print("✅ AI DECISION SUPPORT SYSTEM BERHASIL!")
        print("="*60)
        print(f"\n📁 OUTPUT UNTUK PIMPINAN:")
        print(f"   • 📊 Executive Dashboard: dss_executive_dashboard.png")
        print(f"   • 💼 Comprehensive Report: {results['excel_file']}")
        print(f"   • 🎯 Strategic Plans: {len(results['strategic_plans'])} area strategis")
        print(f"   • 💡 Actionable Recommendations: Ready for implementation")
        print(f"\n🚀 NEXT STEPS: Present findings to leadership and begin implementation!")
    else:
        print(f"\n❌ DSS GAGAL: {results['error']}")

if __name__ == "__main__":
    main()