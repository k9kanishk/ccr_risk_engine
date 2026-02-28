# reporting/visualizations.py
"""
Visualization Module for CCR Reporting
"""
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from datetime import datetime, date, timedelta
from typing import Dict, List, Optional
import io
import base64

# Set style
plt.style.use('seaborn-v0_8-whitegrid')


class CCRVisualizer:
    """
    Visualization engine for CCR exposure reports
    """

    def __init__(self, figsize: tuple = (12, 6)):
        self.figsize = figsize
        self.colors = {
            'pfe': '#E74C3C',      # Red
            'ee': '#3498DB',       # Blue
            'ene': '#2ECC71',      # Green
            'pre_collateral': '#9B59B6',  # Purple
            'post_collateral': '#F39C12', # Orange
            'limit': '#34495E',    # Dark gray
            'breach': '#C0392B',   # Dark red
            'warning': '#F1C40F',  # Yellow
        }

    def plot_exposure_profile(self,
                              exposure_profile,
                              title: str = "Exposure Profile",
                              show_legend: bool = True) -> plt.Figure:
        """
        Plot EE and PFE over time
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        time_years = exposure_profile.time_grid

        # Plot EE with fill
        ax.fill_between(time_years, 0, exposure_profile.expected_exposure / 1e6,
                        alpha=0.3, color=self.colors['ee'], label='EE')
        ax.plot(time_years, exposure_profile.expected_exposure / 1e6,
                color=self.colors['ee'], linewidth=2)

        # Plot PFE
        ax.plot(time_years, exposure_profile.potential_future_exposure / 1e6,
                color=self.colors['pfe'], linewidth=2, label='PFE (97.5%)')

        # Mark peak PFE
        peak_idx = np.argmax(exposure_profile.potential_future_exposure)
        ax.scatter([time_years[peak_idx]],
                   [exposure_profile.potential_future_exposure[peak_idx] / 1e6],
                   color=self.colors['pfe'], s=100, zorder=5, marker='*')

        ax.set_xlabel('Time (Years)', fontsize=12)
        ax.set_ylabel('Exposure (USD Millions)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        if show_legend:
            ax.legend(loc='upper right')

        ax.set_xlim(0, time_years[-1])
        ax.set_ylim(0, None)

        # Add grid
        ax.grid(True, alpha=0.3)

        # Add annotations
        ax.annotate(f'Max PFE: ${exposure_profile.max_pfe/1e6:.1f}M',
                    xy=(0.98, 0.95), xycoords='axes fraction',
                    ha='right', va='top', fontsize=10,
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        return fig

    def plot_pre_vs_post_collateral(self,
                                    pre_exposure,
                                    post_exposure,
                                    title: str = "Pre vs Post Collateral Exposure") -> plt.Figure:
        """
        Compare pre and post collateral exposure profiles
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        time_years = pre_exposure.time_grid

        # Left plot: EE comparison
        ax1.plot(time_years, pre_exposure.expected_exposure / 1e6,
                 color=self.colors['pre_collateral'], linewidth=2,
                 label='Pre-Collateral', linestyle='--')
        ax1.plot(time_years, post_exposure.expected_exposure / 1e6,
                 color=self.colors['post_collateral'], linewidth=2,
                 label='Post-Collateral')
        ax1.fill_between(time_years,
                         post_exposure.expected_exposure / 1e6,
                         pre_exposure.expected_exposure / 1e6,
                         alpha=0.2, color='green', label='Collateral Benefit')

        ax1.set_xlabel('Time (Years)')
        ax1.set_ylabel('Expected Exposure (USD Millions)')
        ax1.set_title('Expected Exposure (EE)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Right plot: PFE comparison
        ax2.plot(time_years, pre_exposure.potential_future_exposure / 1e6,
                 color=self.colors['pre_collateral'], linewidth=2,
                 label='Pre-Collateral', linestyle='--')
        ax2.plot(time_years, post_exposure.potential_future_exposure / 1e6,
                 color=self.colors['post_collateral'], linewidth=2,
                 label='Post-Collateral')
        ax2.fill_between(time_years,
                         post_exposure.potential_future_exposure / 1e6,
                         pre_exposure.potential_future_exposure / 1e6,
                         alpha=0.2, color='green', label='Collateral Benefit')

        ax2.set_xlabel('Time (Years)')
        ax2.set_ylabel('PFE (USD Millions)')
        ax2.set_title('Potential Future Exposure (PFE 97.5%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        return fig

    def plot_limit_utilization(self,
                               utilizations: pd.DataFrame,
                               title: str = "Limit Utilization Summary") -> plt.Figure:
        """
        Bar chart of limit utilizations with color coding
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Sort by utilization
        df = utilizations.sort_values('Utilization %', ascending=True).tail(15)

        # Color bars based on severity
        colors = []
        for util_pct in df['Utilization %']:
            if util_pct >= 100:
                colors.append(self.colors['breach'])
            elif util_pct >= 95:
                colors.append(self.colors['warning'])
            elif util_pct >= 80:
                colors.append('#F39C12')  # Orange
            else:
                colors.append(self.colors['ee'])

        bars = ax.barh(range(len(df)), df['Utilization %'], color=colors, alpha=0.8)

        # Add limit line at 100%
        ax.axvline(x=100, color=self.colors['limit'], linestyle='--',
                   linewidth=2, label='Limit (100%)')

        # Labels
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels([f"{row['Entity']} ({row['Type']})"
                            for _, row in df.iterrows()])
        ax.set_xlabel('Utilization %')
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Add value labels on bars
        for i, (bar, val) in enumerate(zip(bars, df['Utilization %'])):
            ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}%', va='center', fontsize=9)

        ax.set_xlim(0, max(df['Utilization %'].max() * 1.15, 110))
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3, axis='x')

        plt.tight_layout()
        return fig

    def plot_top_counterparties(self,
                                top_cpty_df: pd.DataFrame,
                                title: str = "Top Counterparties by PFE") -> plt.Figure:
        """
        Horizontal bar chart of top counterparties
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        df = top_cpty_df.head(10)
        y_pos = range(len(df))

        # Create bars
        bars = ax.barh(y_pos, df['Max PFE'] / 1e6, color=self.colors['pfe'], alpha=0.7)

        # Add limit markers
        for i, (idx, row) in enumerate(df.iterrows()):
            if row['PFE Limit'] < float('inf'):
                ax.scatter([row['PFE Limit'] / 1e6], [i],
                           marker='|', s=200, color=self.colors['limit'],
                           linewidths=2, zorder=5)

        # Labels
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"{row['Name']} ({row['Rating']})"
                            for _, row in df.iterrows()])
        ax.set_xlabel('PFE (USD Millions)')
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Add value labels
        for bar, val in zip(bars, df['Max PFE'] / 1e6):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f'${val:.1f}M', va='center', fontsize=9)

        ax.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        return fig

    def plot_exposure_heatmap(self,
                              exposures: Dict,
                              title: str = "Counterparty Exposure Heatmap") -> plt.Figure:
        """
        Heatmap showing exposure over time by counterparty
        """
        fig, ax = plt.subplots(figsize=(14, 6))

        # Build matrix
        cp_ids = list(exposures.keys())
        if not cp_ids:
            return fig

        time_grid = exposures[cp_ids[0]].total_post_collateral.time_grid

        # Sample time points (quarterly)
        time_indices = [0] + [i for i in range(len(time_grid)) if time_grid[i] % 0.25 < 0.05]
        time_labels = [f'{time_grid[i]:.1f}Y' for i in time_indices]

        matrix = np.zeros((len(cp_ids), len(time_indices)))

        for i, cp_id in enumerate(cp_ids):
            pfe = exposures[cp_id].total_post_collateral.potential_future_exposure
            for j, t_idx in enumerate(time_indices):
                matrix[i, j] = pfe[t_idx] / 1e6

        # Create heatmap
        im = ax.imshow(matrix, cmap='YlOrRd', aspect='auto')

        # Labels
        ax.set_xticks(range(len(time_indices)))
        ax.set_xticklabels(time_labels)
        ax.set_yticks(range(len(cp_ids)))
        ax.set_yticklabels(cp_ids)

        ax.set_xlabel('Time Horizon')
        ax.set_ylabel('Counterparty')
        ax.set_title(title, fontsize=14, fontweight='bold')

        # Colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('PFE (USD Millions)')

        plt.tight_layout()
        return fig

    def create_summary_dashboard(self,
                                 exposures: Dict,
                                 utilizations: pd.DataFrame,
                                 valuation_date: date) -> plt.Figure:
        """
        Create a summary dashboard with multiple panels
        """
        fig = plt.figure(figsize=(16, 12))

        # Create grid
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

        # Panel 1: Total portfolio exposure (top left)
        ax1 = fig.add_subplot(gs[0, :2])

        total_ee = np.zeros(len(list(exposures.values())[0].total_post_collateral.time_grid))
        total_pfe = np.zeros_like(total_ee)
        time_grid = list(exposures.values())[0].total_post_collateral.time_grid

        for cp_exp in exposures.values():
            total_ee += cp_exp.total_post_collateral.expected_exposure
            total_pfe = np.maximum(total_pfe,
                                   total_pfe + cp_exp.total_post_collateral.potential_future_exposure * 0.3)

        ax1.fill_between(time_grid, 0, total_ee / 1e6, alpha=0.3,
                         color=self.colors['ee'], label='Total EE')
        ax1.plot(time_grid, total_ee / 1e6, color=self.colors['ee'], linewidth=2)
        ax1.set_title('Portfolio Expected Exposure', fontweight='bold')
        ax1.set_xlabel('Time (Years)')
        ax1.set_ylabel('USD Millions')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Panel 2: Key metrics (top right)
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.axis('off')

        total_notional = sum(e.gross_notional for e in exposures.values())
        max_total_pfe = sum(e.total_post_collateral.max_pfe for e in exposures.values())
        total_epe = sum(e.total_post_collateral.expected_positive_exposure for e in exposures.values())
        num_breaches = len(utilizations[utilizations['Utilization %'] >= 100])

        metrics_text = f"""
        KEY METRICS
        \u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550\u2550
        Valuation Date: {valuation_date}

        Portfolio Summary:
        \u2022 Counterparties: {len(exposures)}
        \u2022 Gross Notional: ${total_notional/1e9:.2f}B
        \u2022 Max PFE: ${max_total_pfe/1e6:.1f}M
        \u2022 EPE: ${total_epe/1e6:.1f}M

        Limit Status:
        \u2022 Active Breaches: {num_breaches}
        \u2022 Warnings: {len(utilizations[(utilizations['Utilization %'] >= 95) & (utilizations['Utilization %'] < 100)])}
        """
        ax2.text(0.1, 0.9, metrics_text, transform=ax2.transAxes,
                 fontsize=10, verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))

        # Panel 3: Top counterparties (middle left)
        ax3 = fig.add_subplot(gs[1, :2])

        cp_data = []
        for cp_id, cp_exp in exposures.items():
            cp_data.append({
                'ID': cp_id,
                'PFE': cp_exp.total_post_collateral.max_pfe
            })
        cp_df = pd.DataFrame(cp_data).sort_values('PFE', ascending=True)

        ax3.barh(cp_df['ID'], cp_df['PFE'] / 1e6, color=self.colors['pfe'], alpha=0.7)
        ax3.set_title('Counterparty PFE Ranking', fontweight='bold')
        ax3.set_xlabel('Max PFE (USD Millions)')
        ax3.grid(True, alpha=0.3, axis='x')

        # Panel 4: Limit utilization pie (middle right)
        ax4 = fig.add_subplot(gs[1, 2])

        severity_counts = utilizations['Severity'].value_counts()
        colors_pie = [self.colors.get(s.lower(), 'gray') for s in severity_counts.index]
        ax4.pie(severity_counts.values, labels=severity_counts.index,
                colors=colors_pie, autopct='%1.0f%%', startangle=90)
        ax4.set_title('Limit Status Distribution', fontweight='bold')

        # Panel 5: Utilization bars (bottom)
        ax5 = fig.add_subplot(gs[2, :])

        util_sorted = utilizations.sort_values('Utilization %', ascending=False).head(10)
        colors_bar = [self.colors['breach'] if u >= 100 else
                      self.colors['warning'] if u >= 95 else
                      self.colors['ee'] for u in util_sorted['Utilization %']]

        bars = ax5.bar(range(len(util_sorted)), util_sorted['Utilization %'],
                       color=colors_bar, alpha=0.7)
        ax5.axhline(y=100, color=self.colors['limit'], linestyle='--',
                    linewidth=2, label='Limit')
        ax5.set_xticks(range(len(util_sorted)))
        ax5.set_xticklabels([f"{row['Entity']}\n({row['Type']})"
                             for _, row in util_sorted.iterrows()],
                            fontsize=8, rotation=45, ha='right')
        ax5.set_ylabel('Utilization %')
        ax5.set_title('Top 10 Limit Utilizations', fontweight='bold')
        ax5.legend()
        ax5.grid(True, alpha=0.3, axis='y')

        fig.suptitle(f'CCR Risk Dashboard - {valuation_date}',
                     fontsize=16, fontweight='bold', y=1.02)

        return fig
