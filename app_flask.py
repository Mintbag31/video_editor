from flask import Flask, render_template, request, jsonify, send_file
import cv2
import tempfile
import os
from pathlib import Path
from video_processor_web import VideoProcessor
import threading
import uuid
import time

app = Flask(__name__)
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
app.config['SECRET_KEY'] = 'your-secret-key-here'
app.config['UPLOAD_FOLDER'] = 'temp'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

processing_results = {}
video_processors = {}
current_operations = {}


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    try:
        print("Получен запрос на загрузку видео")
        if 'video' not in request.files:
            print("Нет файла video в запросе")
            return jsonify({'error': 'No video file'}), 400

        file = request.files['video']
        print(f"Получен файл: {file.filename}")

        if file.filename == '':
            print("Имя файла пустое")
            return jsonify({'error': 'No selected file'}), 400

        allowed_extensions = {'mp4', 'avi', 'mov', 'mkv', 'wmv'}
        file_extension = file.filename.rsplit('.', 1)[1].lower() if '.' in file.filename else ''

        if file_extension not in allowed_extensions:
            return jsonify({'error': f'Неподдерживаемый формат файла. Разрешены: {", ".join(allowed_extensions)}'}), 400

        file_id = str(uuid.uuid4())
        filename = f"{file_id}_{file.filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        print(f"Сохраняем файл как: {filepath}")
        file.save(filepath)

        if not os.path.exists(filepath):
            return jsonify({'error': 'Не удалось сохранить файл'}), 500

        print("Файл сохранен, открываем видео...")
        cap = cv2.VideoCapture(filepath)

        if not cap.isOpened():
            print("Не удалось открыть видеофайл")
            return jsonify({'error': 'Не удалось открыть видеофайл'}), 500

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        print(f"Видео информация: {total_frames} кадров, {fps} FPS, {width}x{height}")

        if file_id in processing_results:
            cleanup_old_files(file_id)

        processing_results[file_id] = {
            'filepath': filepath,
            'filename': file.filename,
            'total_frames': total_frames,
            'fps': fps,
            'resolution': (width, height),
            'status': 'uploaded'
        }

        # Создаем отдельный процессор для этого файла
        video_processors[file_id] = VideoProcessor()

        return jsonify({
            'file_id': file_id,
            'filename': file.filename,
            'total_frames': total_frames,
            'fps': fps,
            'resolution': f"{width}x{height}"
        })

    except Exception as e:
        print(f"Ошибка при загрузке видео: {str(e)}")
        return jsonify({'error': f'Ошибка загрузки: {str(e)}'}), 500


def cleanup_old_files(file_id):
    try:
        if file_id in processing_results:
            preview_path = processing_results[file_id].get('preview_path')
            if preview_path and os.path.exists(preview_path):
                os.remove(preview_path)

            export_path = processing_results[file_id].get('export_path')
            if export_path and os.path.exists(export_path):
                os.remove(export_path)

            filepath = processing_results[file_id].get('filepath')
            if filepath and os.path.exists(filepath):
                os.remove(filepath)

            del processing_results[file_id]

        # Удаляем процессор для этого файла
        if file_id in video_processors:
            if file_id in video_processors:
                video_processors[file_id].stop_processing()
            del video_processors[file_id]

        print(f"Очищены файлы и процессор для {file_id}")
    except Exception as e:
        print(f"Ошибка при очистке файлов: {e}")


@app.route('/cleanup/<file_id>', methods=['POST'])
def cleanup_files(file_id):
    if file_id in processing_results:
        cleanup_old_files(file_id)
        return jsonify({'status': 'cleaned'})
    return jsonify({'error': 'File not found'}), 404


@app.route('/process', methods=['POST'])
def process_video():
    data = request.json
    file_id = data.get('file_id')
    min_confidence = data.get('min_confidence', 0.3)
    min_size = data.get('min_size', 0.02)
    max_size = data.get('max_size', 0.9)
    buffer_before = data.get('buffer_before', 15)
    buffer_after = data.get('buffer_after', 25)
    merge_gap = data.get('merge_gap', 50)

    if file_id not in processing_results:
        return jsonify({'error': 'File not found'}), 404

    # Останавливаем предыдущую операцию если она есть
    if file_id in current_operations:
        video_processors[file_id].stop_processing()
        time.sleep(0.5)

    # ПОЛНЫЙ СБРОС ПРОЦЕССОРА ПЕРЕД НОВЫМ ЗАПУСКОМ
    if file_id in video_processors:
        video_processors[file_id].reset_processor()

    current_operations[file_id] = {
        'stop': False,
        'type': 'detection',
        'thread': None
    }

    def process_thread():
        try:
            processing_results[file_id]['status'] = 'processing'
            processing_results[file_id]['progress'] = 0

            def progress_callback(x):
                if file_id in current_operations and not current_operations[file_id]['stop']:
                    processing_results[file_id]['progress'] = x

            segments, fps, total_frames, resolution = video_processors[file_id].detect_human_segments(
                processing_results[file_id]['filepath'],
                min_confidence,
                min_size,
                max_size,
                buffer_before,
                buffer_after,
                merge_gap,
                progress_callback=progress_callback
            )

            if file_id in current_operations and not current_operations[file_id]['stop']:
                processing_results[file_id].update({
                    'segments': segments,
                    'status': 'processed',
                    'segments_count': len(segments),
                    'progress': 100
                })
                print(f"Обнаружено сегментов: {len(segments)}")
            else:
                processing_results[file_id]['status'] = 'stopped'
                processing_results[file_id]['progress'] = 0
                print("Обнаружение сегментов остановлено")

        except Exception as e:
            processing_results[file_id]['status'] = 'error'
            processing_results[file_id]['error'] = str(e)
            processing_results[file_id]['progress'] = 0
            print(f"Ошибка при обнаружении сегментов: {e}")
        finally:
            if file_id in current_operations:
                del current_operations[file_id]

    thread = threading.Thread(target=process_thread)
    thread.daemon = True
    thread.start()

    current_operations[file_id]['thread'] = thread

    return jsonify({'status': 'processing_started'})


@app.route('/status/<file_id>')
def get_status(file_id):
    if file_id not in processing_results:
        return jsonify({'error': 'File not found'}), 404

    result = processing_results[file_id].copy()

    # Добавляем информацию о файлах если они есть
    if 'preview_path' in result and os.path.exists(result['preview_path']):
        result['preview_exists'] = True
        result['preview_size'] = os.path.getsize(result['preview_path'])
    else:
        result['preview_exists'] = False

    if 'export_path' in result and os.path.exists(result['export_path']):
        result['export_exists'] = True
        result['export_size'] = os.path.getsize(result['export_path'])
    else:
        result['export_exists'] = False

    # Проверяем наличие сегментов
    if 'segments' in result:
        result['has_segments'] = True
        result['segments_count'] = len(result['segments'])
    else:
        result['has_segments'] = False
        result['segments_count'] = 0

    if 'filepath' in result:
        del result['filepath']

    return jsonify(result)


@app.route('/preview', methods=['POST'])
def create_preview():
    data = request.json
    file_id = data.get('file_id')

    if file_id not in processing_results:
        return jsonify({'error': 'File not found'}), 404

    if 'segments' not in processing_results[file_id] or not processing_results[file_id]['segments']:
        return jsonify({'error': 'File not processed. Please run "Find people" first.'}), 400

    # Останавливаем предыдущую операцию если она есть
    if file_id in current_operations:
        video_processors[file_id].stop_processing()
        time.sleep(0.5)

    # СБРОС ПРОЦЕССОРА ПЕРЕД ЗАПУСКОМ ПРЕВЬЮ
    if file_id in video_processors:
        video_processors[file_id].reset_processor()

    current_operations[file_id] = {
        'stop': False,
        'type': 'preview',
        'thread': None
    }

    preview_filename = f"preview_{file_id}.mp4"
    preview_path = os.path.join(app.config['UPLOAD_FOLDER'], preview_filename)

    # Удаляем старый preview файл если он существует
    if os.path.exists(preview_path):
        try:
            os.remove(preview_path)
        except:
            pass

    def preview_thread():
        try:
            processing_results[file_id]['status'] = 'creating_preview'
            processing_results[file_id]['progress'] = 0

            def progress_callback(x):
                if file_id in current_operations and not current_operations[file_id]['stop']:
                    processing_results[file_id]['progress'] = x

            # СОЗДАЕМ ПРЕВЬЮ
            video_processors[file_id].create_preview_video(
                processing_results[file_id]['filepath'],
                processing_results[file_id]['segments'],
                preview_path,
                processing_results[file_id]['fps'],
                processing_results[file_id]['resolution'],
                progress_callback=progress_callback
            )

            # ПРОВЕРЯЕМ ЧТО ФАЙЛ БЫЛ СОЗДАН И НЕ ПУСТОЙ
            if (file_id in current_operations and
                    not current_operations[file_id]['stop'] and
                    os.path.exists(preview_path) and
                    os.path.getsize(preview_path) > 0):

                processing_results[file_id]['preview_path'] = preview_path
                processing_results[file_id]['status'] = 'preview_ready'
                processing_results[file_id]['progress'] = 100
                print(f"Превью успешно создано: {preview_path}, размер: {os.path.getsize(preview_path)} байт")
            else:
                processing_results[file_id]['status'] = 'stopped'
                processing_results[file_id]['progress'] = 0
                # Удаляем битый файл
                if os.path.exists(preview_path):
                    os.remove(preview_path)
                print("Создание превью остановлено")

        except Exception as e:
            processing_results[file_id]['status'] = 'error'
            processing_results[file_id]['error'] = str(e)
            processing_results[file_id]['progress'] = 0
            # Удаляем битый файл при ошибке
            if os.path.exists(preview_path):
                try:
                    os.remove(preview_path)
                except:
                    pass
            print(f"Ошибка при создании превью: {e}")
        finally:
            if file_id in current_operations:
                del current_operations[file_id]

    thread = threading.Thread(target=preview_thread)
    thread.daemon = True
    thread.start()

    current_operations[file_id]['thread'] = thread

    return jsonify({'status': 'preview_creating'})


@app.route('/export', methods=['POST'])
def export_video():
    data = request.json
    file_id = data.get('file_id')

    if file_id not in processing_results:
        return jsonify({'error': 'File not found'}), 404

    if 'segments' not in processing_results[file_id] or not processing_results[file_id]['segments']:
        return jsonify({'error': 'File not processed. Please run "Find people" first.'}), 400

    # Останавливаем предыдущую операцию если она есть
    if file_id in current_operations:
        video_processors[file_id].stop_processing()
        time.sleep(0.5)

    # СБРОС ПРОЦЕССОРА ПЕРЕД ЭКСПОРТОМ
    if file_id in video_processors:
        video_processors[file_id].reset_processor()

    current_operations[file_id] = {
        'stop': False,
        'type': 'export',
        'thread': None
    }

    export_filename = f"export_{file_id}.mp4"
    export_path = os.path.join(app.config['UPLOAD_FOLDER'], export_filename)

    # Удаляем старый export файл если он существует
    if os.path.exists(export_path):
        try:
            os.remove(export_path)
        except:
            pass

    def export_thread():
        try:
            processing_results[file_id]['status'] = 'exporting'
            processing_results[file_id]['progress'] = 0

            def progress_callback(x):
                if file_id in current_operations and not current_operations[file_id]['stop']:
                    processing_results[file_id]['progress'] = x

            video_processors[file_id].remove_human_segments(
                processing_results[file_id]['filepath'],
                processing_results[file_id]['segments'],
                export_path,
                processing_results[file_id]['fps'],
                processing_results[file_id]['resolution'],
                progress_callback=progress_callback
            )

            # ПРОВЕРЯЕМ ЧТО ФАЙЛ БЫЛ СОЗДАН И НЕ ПУСТОЙ
            if (file_id in current_operations and
                    not current_operations[file_id]['stop'] and
                    os.path.exists(export_path) and
                    os.path.getsize(export_path) > 0):

                processing_results[file_id]['export_path'] = export_path
                processing_results[file_id]['status'] = 'export_ready'
                processing_results[file_id]['progress'] = 100
                print(f"Экспорт успешно создан: {export_path}, размер: {os.path.getsize(export_path)} байт")
            else:
                processing_results[file_id]['status'] = 'stopped'
                processing_results[file_id]['progress'] = 0
                # Удаляем битый файл
                if os.path.exists(export_path):
                    os.remove(export_path)
                print("Экспорт остановлен")

        except Exception as e:
            processing_results[file_id]['status'] = 'error'
            processing_results[file_id]['error'] = str(e)
            processing_results[file_id]['progress'] = 0
            # Удаляем битый файл при ошибке
            if os.path.exists(export_path):
                try:
                    os.remove(export_path)
                except:
                    pass
            print(f"Ошибка при экспорте: {e}")
        finally:
            if file_id in current_operations:
                del current_operations[file_id]

    thread = threading.Thread(target=export_thread)
    thread.daemon = True
    thread.start()

    current_operations[file_id]['thread'] = thread

    return jsonify({'status': 'export_started'})


@app.route('/stop/<file_id>', methods=['POST'])
def stop_processing(file_id):
    if file_id in current_operations:
        operation_type = current_operations[file_id]['type']
        current_operations[file_id]['stop'] = True

        # ВЫЗЫВАЕМ STOP_PROCESSING У ПРОЦЕССОРА
        if file_id in video_processors:
            video_processors[file_id].stop_processing()

        # ПРОСТО УСТАНАВЛИВАЕМ СТАТУС STOPPED И СБРАСЫВАЕМ ПРОГРЕСС
        if file_id in processing_results:
            processing_results[file_id]['status'] = 'stopped'
            processing_results[file_id]['progress'] = 0

        # ДАЕМ ВРЕМЯ ПОТОКУ ЗАВЕРШИТЬСЯ
        time.sleep(0.5)

        if file_id in current_operations:
            del current_operations[file_id]

        print(f"Операция {operation_type} для {file_id} остановлена")
        return jsonify({'status': 'stopped'})

    return jsonify({'error': 'No operation to stop'}), 404


@app.route('/download/<file_id>')
def download_video(file_id):
    if file_id not in processing_results:
        return jsonify({'error': 'File not found'}), 404

    if 'preview_path' not in processing_results[file_id]:
        return jsonify({'error': 'Preview not available - no preview path'}), 404

    preview_path = processing_results[file_id]['preview_path']

    if not preview_path or not os.path.exists(preview_path):
        # Пытаемся найти файл по стандартному имени
        preview_filename = f"preview_{file_id}.mp4"
        alternative_path = os.path.join(app.config['UPLOAD_FOLDER'], preview_filename)

        if os.path.exists(alternative_path):
            # Обновляем путь в processing_results
            processing_results[file_id]['preview_path'] = alternative_path
            preview_path = alternative_path
        else:
            return jsonify({'error': f'Preview file not found. Path: {preview_path}'}), 404

    # Проверяем что файл не пустой
    if os.path.getsize(preview_path) == 0:
        return jsonify({'error': 'Preview file is empty'}), 404

    try:
        return send_file(
            preview_path,
            as_attachment=True,
            download_name=f"preview_{processing_results[file_id]['filename']}",
            mimetype='video/mp4'
        )
    except Exception as e:
        print(f"Ошибка при отправке файла: {e}")
        return jsonify({'error': f'Download error: {str(e)}'}), 500


@app.route('/download_export/<file_id>')
def download_export(file_id):
    if file_id not in processing_results:
        return jsonify({'error': 'File not found'}), 404

    if 'export_path' not in processing_results[file_id]:
        return jsonify({'error': 'Export not available - no export path'}), 404

    export_path = processing_results[file_id]['export_path']

    if not export_path or not os.path.exists(export_path):
        # Пытаемся найти файл по стандартному имени
        export_filename = f"export_{file_id}.mp4"
        alternative_path = os.path.join(app.config['UPLOAD_FOLDER'], export_filename)

        if os.path.exists(alternative_path):
            # Обновляем путь в processing_results
            processing_results[file_id]['export_path'] = alternative_path
            export_path = alternative_path
        else:
            return jsonify({'error': f'Export file not found. Path: {export_path}'}), 404

    # Проверяем что файл не пустой
    if os.path.getsize(export_path) == 0:
        return jsonify({'error': 'Export file is empty'}), 404

    try:
        return send_file(
            export_path,
            as_attachment=True,
            download_name=f"processed_{processing_results[file_id]['filename']}",
            mimetype='video/mp4'
        )
    except Exception as e:
        print(f"Ошибка при отправке файла: {e}")
        return jsonify({'error': f'Download error: {str(e)}'}), 500


if __name__ == '__main__':
    print("Запуск Flask приложения...")
    print("Откройте http://localhost:5000 в браузере")
    app.run(debug=True, host='0.0.0.0', port=5000)