(function () {
  'use strict';

  function formatMoney(val) {
    return Number(val || 0).toLocaleString(undefined, { maximumFractionDigits: 0 });
  }

  function renderMonthlyChart(containerId, monthsData) {
    const el = document.getElementById(containerId);
    if (!el) return;
    if (!monthsData || monthsData.length === 0) {
      el.innerHTML = '<p style="color:#64748b;margin:1rem 0;">No monthly records yet. Add income and expenses to see trends.</p>';
      return;
    }

    const width = Math.max(540, monthsData.length * 88);
    const height = 240;
    const padL = 62, padR = 20, padT = 20, padB = 38;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const maxVal = Math.max(
      100,
      ...monthsData.flatMap((m) => [m.income, m.expenses, m.savings])
    );

    const groupW = plotW / monthsData.length;
    const barW = Math.min(20, Math.max(10, groupW / 4.2));

    let barsSvg = '';
    let labelsSvg = '';
    monthsData.forEach((m, i) => {
      const cx = padL + i * groupW + groupW / 2;
      const items = [
        { val: m.income, color: '#2563eb', offset: -barW * 1.15 },
        { val: m.expenses, color: '#f59e0b', offset: 0 },
        { val: m.savings, color: '#14b8a6', offset: barW * 1.15 },
      ];
      items.forEach((it) => {
        const h = (it.val / maxVal) * plotH;
        const x = cx + it.offset - barW / 2;
        const y = padT + plotH - h;
        barsSvg += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${barW}" height="${h.toFixed(1)}" rx="3" fill="${it.color}"><title>${m.label}: ${formatMoney(it.val)}</title></rect>`;
      });
      labelsSvg += `<text x="${cx.toFixed(1)}" y="${height - 12}" text-anchor="middle" font-size="11" fill="#64748b">${m.label}</text>`;
    });

    let gridSvg = '';
    for (let step = 0; step <= 4; step++) {
      const v = (maxVal / 4) * step;
      const y = padT + plotH - (step / 4) * plotH;
      gridSvg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${width - padR}" y2="${y.toFixed(1)}" stroke="#e2e8f0" stroke-dasharray="3,3" />`;
      gridSvg += `<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="10" fill="#64748b">${formatMoney(v)}</text>`;
    }

    el.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}" role="img" aria-label="Monthly Income, Expenses and Savings Chart">
        ${gridSvg}
        ${barsSvg}
        ${labelsSvg}
      </svg>
      <div style="display:flex;gap:1.25rem;font-size:0.82rem;color:#475569;margin-top:0.35rem;">
        <span><strong style="color:#2563eb;">■</strong> Income</span>
        <span><strong style="color:#f59e0b;">■</strong> Expenses</span>
        <span><strong style="color:#14b8a6;">■</strong> Savings</span>
      </div>
    `;
  }

  function renderCategoryChart(containerId, categoriesData) {
    const el = document.getElementById(containerId);
    if (!el) return;
    if (!categoriesData || categoriesData.length === 0) {
      el.innerHTML = '<p style="color:#64748b;margin:1rem 0;">No expense categories recorded for this month.</p>';
      return;
    }

    const maxAmt = Math.max(1, ...categoriesData.map((c) => c.amount));
    const colors = ['#2563eb', '#14b8a6', '#f59e0b', '#6366f1', '#ec4899', '#0ea5e9', '#10b981', '#64748b'];

    el.innerHTML = categoriesData.map((c, idx) => {
      const pct = Math.max(3, (c.amount / maxAmt) * 100);
      const color = colors[idx % colors.length];
      return `
        <div style="margin-bottom:0.65rem;">
          <div style="display:flex;justify-content:space-between;font-size:0.85rem;margin-bottom:0.2rem;">
            <span style="font-weight:600;color:#1e293b;">${c.label}</span>
            <span style="color:#475569;">${formatMoney(c.amount)} (${c.share_pct}%)</span>
          </div>
          <div style="background:#e2e8f0;height:9px;border-radius:999px;overflow:hidden;">
            <div style="width:${pct.toFixed(1)}%;height:100%;background:${color};border-radius:999px;"></div>
          </div>
        </div>
      `;
    }).join('');
  }

  function initCharts() {
    const monthsScript = document.getElementById('chart-months-data');
    if (monthsScript) {
      try {
        renderMonthlyChart('monthly-trend-chart', JSON.parse(monthsScript.textContent));
      } catch (e) {}
    }
    const catScript = document.getElementById('chart-categories-data');
    if (catScript) {
      try {
        renderCategoryChart('category-breakdown-chart', JSON.parse(catScript.textContent));
      } catch (e) {}
    }
  }

  function initWhatIfSimulator() {
    const form = document.getElementById('whatif-form');
    if (!form) return;

    const outputBox = document.getElementById('whatif-result');
    form.addEventListener('submit', async function (evt) {
      evt.preventDefault();
      const csrfInput = form.querySelector('input[name="csrfmiddlewaretoken"]');
      const payload = {
        month_index: Number(form.querySelector('[name="month_index"]').value || 1),
        income: Number(form.querySelector('[name="income"]').value || 0),
        total_expenses: Number(form.querySelector('[name="total_expenses"]').value || 0),
        loan_repayment: Number(form.querySelector('[name="loan_repayment"]').value || 0),
        savings: Number(form.querySelector('[name="savings"]').value || 0),
      };

      outputBox.innerHTML = '<p style="color:#64748b;">Running ML models...</p>';
      try {
        const res = await fetch('/api/predict/', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-CSRFToken': csrfInput ? csrfInput.value : '',
          },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok) {
          outputBox.innerHTML = `<div class="alert alert-danger">${data.error || 'Prediction failed.'}</div>`;
          return;
        }
        const recsHtml = (data.recommendations || [])
          .map((r) => `<li><strong>${r.title}:</strong> ${r.message}</li>`)
          .join('');
        const clusterName = data.cluster ? data.cluster.name : 'N/A';
        outputBox.innerHTML = `
          <div class="alert alert-info" style="margin-bottom:0.75rem;">
            <strong>Predicted Next-Month Expenses:</strong> ${formatMoney(data.predicted_expenses)}
            <br><span style="font-size:0.86rem;">Change vs current month: ${data.delta >= 0 ? '+' : ''}${formatMoney(data.delta)} (${data.delta_pct}%)</span>
          </div>
          <p style="margin:0.4rem 0;"><strong>Assigned Cluster:</strong> <span class="badge badge-teal">${clusterName}</span></p>
          <ul style="margin:0.5rem 0 0;padding-left:1.2rem;font-size:0.9rem;">${recsHtml}</ul>
        `;
      } catch (err) {
        outputBox.innerHTML = '<div class="alert alert-danger">Network error calling prediction API.</div>';
      }
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    initCharts();
    initWhatIfSimulator();
  });
})();
