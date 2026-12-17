"""English scientific figures from completed evaluations only."""
from pathlib import Path


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    return plt


def comparison_plot(root, report):
    plt = pyplot()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax, key, title in zip(axes,
        ('success_rate', 'mean_final_reward', 'mean_completion_or_timeout_seconds'),
        ('Success rate', 'Mean final reward', 'Mean episode end time (sim s)')):
        values = [report[d][key] for d in ('raw', 'robotdlss')]
        ax.bar(['Original sim', 'RobotDLSS'], values, color=['#34745c', '#2463a6'], width=.6)
        ax.set_title(title)
        for i, value in enumerate(values):
            ax.text(i, value, f'{100*value:.1f}%' if key == 'success_rate' else f'{value:.3f}',
                    ha='center', va='bottom')
        ax.set_ylim(0, 1.13 if key != 'mean_completion_or_timeout_seconds' else report['timeout_seconds']*1.13)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f"100 Worlds / Policy Seed {report['policy_seed']}", fontsize=17)
    fig.tight_layout()
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(Path(root)/f'full100_comparison.{ext}', dpi=180)
    plt.close(fig)


def alpha_plot(root, protocol, rows, stem):
    plt = pyplot()
    ordered = sorted(rows, key=lambda r: r['alpha'])
    x = [100*r['alpha'] for r in ordered]; y = [r['simulation_seconds'] for r in ordered]
    fig, ax = plt.subplots(figsize=(14, 6))
    minimum = min(v for v in x if v > 0)
    ax.set_xscale('symlog', base=2, linthresh=minimum, linscale=.6)
    ax.plot(x, y, color='#2463a6', lw=2)
    for row, px, py in zip(ordered, x, y):
        marker = ('D' if row['success'] else 's') if row.get('historical_reference') else ('o' if row['success'] else 'x')
        ax.scatter([px], [py], marker=marker, color='#2463a6' if row['success'] else '#ba3b4b', s=60, zorder=3)
    timeout = protocol['timeout_seconds']
    ax.axhline(timeout, color='#ba3b4b', ls='--', lw=1)
    ax.text(.99, timeout-2, f'Timeout: {timeout:g} s', transform=ax.get_yaxis_transform(), ha='right', va='top')
    ax.set_xticks(x, [f'{v:.6g}' for v in x], rotation=30, ha='right')
    ax.set_xlim(-minimum*.2, 115); ax.set_ylim(0, timeout*1.12)
    ax.set_title(f"World {protocol['world']} / Policy Seed {protocol['policy_seed']}", fontsize=17)
    ax.set_xlabel('Original sim RGB weight (%) — fixed per episode\nNonlinear x axis: linear near 0, then log2')
    ax.set_ylabel('Completion / Timeout Time (simulation s)')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    for ext in ('png', 'pdf', 'svg'):
        fig.savefig(Path(root)/(stem+'.'+ext), dpi=180)
    plt.close(fig)
