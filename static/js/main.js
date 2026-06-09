// static/js/main.js
document.addEventListener('DOMContentLoaded', function() {
    const fileInput = document.getElementById('fileInput');
    const previewImg = document.getElementById('previewImg');
    const imagePreview = document.getElementById('imagePreview');
    const btnPredict = document.getElementById('btnPredict');
    const uploadForm = document.getElementById('uploadForm');
    const dropZone = document.getElementById('dropZone');

    // Menampilkan Preview Gambar saat dipilih
    if(fileInput) {
        fileInput.addEventListener('change', function() {
            if (this.files && this.files[0]) {
                const reader = new FileReader();
                reader.onload = function(e) {
                    previewImg.src = e.target.result;
                    imagePreview.classList.remove('d-none');
                    btnPredict.disabled = false;
                    dropZone.classList.add('d-none'); // Sembunyikan area drop
                }
                reader.readAsDataURL(this.files[0]);
            }
        });
    }

    // Mengirim gambar ke backend (Flask) saat tombol ditekan
    if(uploadForm) {
        uploadForm.addEventListener('submit', async function(e) {
            e.preventDefault();
            const formData = new FormData();
            formData.append('file', fileInput.files[0]);

            // Tampilkan animasi loading
            document.getElementById('result-container').style.display = 'block';
            document.getElementById('loadingSpinner').classList.remove('d-none');
            document.getElementById('predictionResult').classList.add('d-none');
            btnPredict.disabled = true; // Nonaktifkan tombol sementara

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    body: formData
                });
                const data = await response.json();

                // Sembunyikan loading
                document.getElementById('loadingSpinner').classList.add('d-none');
                btnPredict.disabled = false;
                
                if(data.success) {
                    // Tampilkan Hasil
                    document.getElementById('predictionResult').classList.remove('d-none');
                    document.getElementById('diseaseName').innerText = data.disease;
                    document.getElementById('solutionText').innerText = data.solution;
                    
                    if(data.confidence) {
                        const confBadge = document.getElementById('confidenceBadge');
                        confBadge.style.display = 'block';
                        confBadge.innerText = data.confidence + '%';
                    }
                    
                    // Ubah warna teks berdasarkan hasil (Merah untuk sakit, Hijau untuk sehat)
                    if(data.disease !== 'Healthy') {
                        document.getElementById('diseaseName').style.background = 'linear-gradient(135deg, #ff4b1f, #ff9068)';
                        document.getElementById('diseaseName').style.webkitBackgroundClip = 'text';
                    } else {
                        document.getElementById('diseaseName').style.background = 'var(--green-gradient)';
                        document.getElementById('diseaseName').style.webkitBackgroundClip = 'text';
                    }
                } else {
                    alert('Error: ' + data.error);
                }
            } catch (error) {
                console.error('Error:', error);
                alert('Terjadi kesalahan pada server saat memproses gambar.');
                document.getElementById('loadingSpinner').classList.add('d-none');
                btnPredict.disabled = false;
            }
        });
    }

    // Tombol Reset / Deteksi Gambar Lain
    const btnReset = document.getElementById('btnReset');
    if(btnReset) {
        btnReset.addEventListener('click', function() {
            // Sembunyikan hasil
            document.getElementById('result-container').style.display = 'none';
            document.getElementById('predictionResult').classList.add('d-none');
            
            // Kembalikan area upload
            uploadForm.reset();
            imagePreview.classList.add('d-none');
            dropZone.classList.remove('d-none');
            btnPredict.disabled = true;
            
            // Scroll ke atas (opsional)
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
    }
});