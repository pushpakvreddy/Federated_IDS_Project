document.addEventListener('DOMContentLoaded', () => {
    // 1. Reveal on Scroll Initialization
    const revealObserver = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.classList.add('active');
                
                // If it's a metric card, start the counter
                if (entry.target.querySelector('.counter')) {
                    startCounter(entry.target.querySelector('.counter'));
                }
            }
        });
    }, { threshold: 0.1 });

    document.querySelectorAll('.reveal').forEach(el => revealObserver.observe(el));

    // 2. Metric Counter Function
    function startCounter(el) {
        const target = parseFloat(el.getAttribute('data-target'));
        const duration = 2000; // 2 seconds
        const startTime = performance.now();
        
        function update(currentTime) {
            const elapsed = currentTime - startTime;
            const progress = Math.min(elapsed / duration, 1);
            const value = (progress * target).toFixed(2);
            
            el.innerText = value;
            
            if (progress < 1) {
                requestAnimationFrame(update);
            } else {
                el.innerText = target;
            }
        }
        
        requestAnimationFrame(update);
    }

    // 3. Accuracy Chart Initialization
    const ctx = document.getElementById('accuracyChart').getContext('2d');
    
    // Real Data provided by user
    const rounds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20];
    const accuracyData = [0.11, 0.75, 0.79, 0.78, 0.79, 0.78, 0.788, 0.785, 0.788, 0.789, 0.793, 0.801, 0.799, 0.799, 0.794, 0.786, 0.803, 0.792, 0.798, 0.795, 0.7962];

    new Chart(ctx, {
        type: 'line',
        data: {
            labels: rounds,
            datasets: [{
                label: 'Global Test Accuracy',
                data: accuracyData,
                borderColor: '#3b82f6',
                backgroundColor: 'rgba(59, 130, 246, 0.1)',
                borderWidth: 3,
                tension: 0.4,
                fill: true,
                pointBackgroundColor: '#3b82f6',
                pointBorderColor: '#fff',
                pointRadius: 4,
                pointHoverRadius: 6
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    display: false
                },
                tooltip: {
                    backgroundColor: '#1a1a1e',
                    titleColor: '#fff',
                    bodyColor: '#cbd5e1',
                    padding: 12,
                    borderColor: 'rgba(255,255,255,0.1)',
                    borderWidth: 1,
                    displayColors: false
                }
            },
            scales: {
                x: {
                    grid: {
                        color: 'rgba(255,255,255,0.05)'
                    },
                    ticks: {
                        color: '#64748b'
                    },
                    title: {
                        display: true,
                        text: 'Communication Round',
                        color: '#64748b'
                    }
                },
                y: {
                    min: 0,
                    max: 1.0,
                    grid: {
                        color: 'rgba(255,255,255,0.05)'
                    },
                    ticks: {
                        color: '#64748b',
                        callback: (value) => (value * 100) + '%'
                    }
                }
            }
        }
    });

    // 4. Federated Simulation Logic
    const startSimBtn = document.getElementById('start-sim');
    const simStatus = document.getElementById('sim-status');
    const p1 = document.getElementById('p1');
    const p2 = document.getElementById('p2');

    let isSimulating = false;

    startSimBtn.addEventListener('click', () => {
        if (isSimulating) return;
        isSimulating = true;
        startSimBtn.disabled = true;
        startSimBtn.innerText = 'Simulating...';
        
        let round = 1;
        const totalRounds = 5; // Simplified simulation

        function runRound() {
            simStatus.innerText = `ROUND_${round}: TRAINING_LOCALLY`;
            simStatus.classList.add('text-cyber-blue');
            
            // Progress animation
            p1.style.transition = 'width 1.5s ease-in-out';
            p2.style.transition = 'width 1.5s ease-in-out';
            p1.style.width = '100%';
            p2.style.width = '100%';

            setTimeout(() => {
                simStatus.innerText = `ROUND_${round}: UPDATING_WEIGHTS`;
                simStatus.classList.replace('text-cyber-blue', 'text-cyber-purple');
                
                // Visualize weight flow (opacity effect)
                p1.style.transition = 'none';
                p2.style.transition = 'none';
                p1.style.width = '0%';
                p2.style.width = '0%';

                setTimeout(() => {
                    simStatus.innerText = `ROUND_${round}: AGGREGATING`;
                    simStatus.classList.replace('text-cyber-purple', 'text-white');
                    
                    setTimeout(() => {
                        if (round < totalRounds) {
                            round++;
                            runRound();
                        } else {
                            simStatus.innerText = 'CONVERGENCE_REACHED';
                            simStatus.classList.add('text-cyber-green');
                            startSimBtn.innerText = 'Simulation Complete';
                            isSimulating = false;
                        }
                    }, 1000);
                }, 1000);
            }, 1500);
        }

        runRound();
    });
});
