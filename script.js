const API = 'http://127.0.0.1:5000/api';
const form = document.getElementById('predict-form');
const resultDiv = document.getElementById('result');

form.addEventListener('submit', async e => {
  e.preventDefault();
  const data = Object.fromEntries(new FormData(form).entries());

  // Convert numeric fields
  for (const k in data) {
    if (k !== 'main_crop') data[k] = Number(data[k]);
  }

  resultDiv.style.display = 'none';

  try {
    const res = await fetch(API + '/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(data)
    });

    const j = await res.json();

    if (res.ok) {
      const p = j.cover_crop || j.prediction;
      resultDiv.innerHTML = `
        <strong>Suggested Cover Crop:</strong> ${p}<br>
        ${j.probabilities ? `<pre>${JSON.stringify(j.probabilities, null, 2)}</pre>` : ''}
      `;
      resultDiv.style.display = 'block';
    } else {
      resultDiv.innerHTML = '<strong>Error:</strong> ' + (j.error || 'Unknown');
      resultDiv.style.display = 'block';
    }
  } catch (err) {
    resultDiv.innerHTML = '<strong>Network error:</strong> ' + err;
    resultDiv.style.display = 'block';
  }
});