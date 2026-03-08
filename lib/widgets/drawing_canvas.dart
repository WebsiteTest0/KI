import 'dart:ui' as ui;
import 'package:flutter/material.dart';
import '../theme/app_theme.dart';

/// Controller — speichert Striche in normalisierten Koordinaten [0, 1].
class DrawingController extends ChangeNotifier {
  final List<List<Offset>> _strokes = [];
  List<Offset> _currentStroke = [];
  double canvasSize = 280;

  List<List<Offset>> get strokes => _strokes;
  List<Offset> get currentStroke => _currentStroke;
  bool get isEmpty => _strokes.isEmpty && _currentStroke.isEmpty;

  void startStroke(Offset absolutePoint) {
    _currentStroke = [_normalize(absolutePoint)];
    notifyListeners();
  }

  void addPoint(Offset absolutePoint) {
    _currentStroke.add(_normalize(absolutePoint));
    notifyListeners();
  }

  void endStroke() {
    if (_currentStroke.isNotEmpty) {
      _strokes.add(List.from(_currentStroke));
      _currentStroke = [];
      notifyListeners();
    }
  }

  void clear() {
    _strokes.clear();
    _currentStroke.clear();
    notifyListeners();
  }

  Offset _normalize(Offset p) =>
      Offset((p.dx / canvasSize).clamp(0.0, 1.0), (p.dy / canvasSize).clamp(0.0, 1.0));

  List<List<Offset>> absoluteStrokes(double size) =>
      _strokes.map((s) => s.map((p) => Offset(p.dx * size, p.dy * size)).toList()).toList();

  List<Offset> absoluteCurrentStroke(double size) =>
      _currentStroke.map((p) => Offset(p.dx * size, p.dy * size)).toList();

  // ================================================================
  // Pixel-Export mit MNIST-Preprocessing
  // ================================================================

  Future<List<double>> toPixelArray() async {
    if (isEmpty) return List.filled(784, 0.0);

    const renderSize = 140;
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    canvas.drawRect(
      Rect.fromLTWH(0, 0, renderSize.toDouble(), renderSize.toDouble()),
      Paint()..color = Colors.black,
    );

    final paint = Paint()
      ..color = Colors.white
      ..strokeWidth = renderSize / 11.0
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..style = PaintingStyle.stroke;

    final allStrokes = [..._strokes, if (_currentStroke.isNotEmpty) _currentStroke];
    for (final stroke in allStrokes) {
      if (stroke.isEmpty) continue;
      final pts = stroke.map((p) => Offset(p.dx * renderSize, p.dy * renderSize)).toList();
      if (pts.length == 1) {
        canvas.drawCircle(pts.first, paint.strokeWidth / 2, paint..style = PaintingStyle.fill);
        paint.style = PaintingStyle.stroke;
        continue;
      }
      final path = Path()..moveTo(pts.first.dx, pts.first.dy);
      for (int i = 1; i < pts.length; i++) {
        path.lineTo(pts[i].dx, pts[i].dy);
      }
      canvas.drawPath(path, paint);
    }

    final picture = recorder.endRecording();
    final bigImg = await picture.toImage(renderSize, renderSize);
    final bigData = await bigImg.toByteData(format: ui.ImageByteFormat.rawRgba);
    if (bigData == null) return List.filled(784, 0.0);

    final bigPixels = bigData.buffer.asUint8List();
    final gray = List<double>.filled(renderSize * renderSize, 0.0);
    for (int i = 0; i < renderSize * renderSize; i++) {
      gray[i] = bigPixels[i * 4] / 255.0;
    }

    // Bounding-Box
    int minR = renderSize, maxR = 0, minC = renderSize, maxC = 0;
    for (int r = 0; r < renderSize; r++) {
      for (int c = 0; c < renderSize; c++) {
        if (gray[r * renderSize + c] > 0.05) {
          if (r < minR) minR = r;
          if (r > maxR) maxR = r;
          if (c < minC) minC = c;
          if (c > maxC) maxC = c;
        }
      }
    }
    if (maxR <= minR || maxC <= minC) return List.filled(784, 0.0);

    final bboxH = maxR - minR + 1;
    final bboxW = maxC - minC + 1;
    const fitSize = 20;
    final scaleFactor = fitSize / (bboxH > bboxW ? bboxH : bboxW);
    final newH = (bboxH * scaleFactor).round().clamp(1, fitSize);
    final newW = (bboxW * scaleFactor).round().clamp(1, fitSize);

    final fitted = List<List<double>>.generate(newH, (_) => List<double>.filled(newW, 0.0));
    for (int r = 0; r < newH; r++) {
      for (int c = 0; c < newW; c++) {
        final sr = (minR + (r / newH) * bboxH).floor().clamp(0, renderSize - 1);
        final sc = (minC + (c / newW) * bboxW).floor().clamp(0, renderSize - 1);
        fitted[r][c] = gray[sr * renderSize + sc];
      }
    }

    // Schwerpunkt-Zentrierung
    double massSum = 0, massR = 0, massC = 0;
    for (int r = 0; r < newH; r++) {
      for (int c = 0; c < newW; c++) {
        final v = fitted[r][c];
        massSum += v;
        massR += v * r;
        massC += v * c;
      }
    }
    final comR = massSum > 0 ? massR / massSum : newH / 2.0;
    final comC = massSum > 0 ? massC / massSum : newW / 2.0;
    final offsetR = (14.0 - comR).round();
    final offsetC = (14.0 - comC).round();

    final result = List<double>.filled(784, 0.0);
    for (int r = 0; r < newH; r++) {
      for (int c = 0; c < newW; c++) {
        final dr = r + offsetR;
        final dc = c + offsetC;
        if (dr >= 0 && dr < 28 && dc >= 0 && dc < 28) {
          result[dr * 28 + dc] = fitted[r][c];
        }
      }
    }
    return result;
  }

  Future<List<double>> toRawPixelArray() async {
    if (isEmpty) return List.filled(784, 0.0);
    const targetSize = 28;
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    canvas.drawRect(
      Rect.fromLTWH(0, 0, targetSize.toDouble(), targetSize.toDouble()),
      Paint()..color = Colors.black,
    );
    final paint = Paint()
      ..color = Colors.white
      ..strokeWidth = 2.8
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..style = PaintingStyle.stroke;

    final allStrokes = [..._strokes, if (_currentStroke.isNotEmpty) _currentStroke];
    for (final stroke in allStrokes) {
      if (stroke.isEmpty) continue;
      final pts = stroke.map((p) => Offset(p.dx * targetSize, p.dy * targetSize)).toList();
      if (pts.length == 1) {
        canvas.drawCircle(pts.first, paint.strokeWidth / 2, paint..style = PaintingStyle.fill);
        paint.style = PaintingStyle.stroke;
        continue;
      }
      final path = Path()..moveTo(pts.first.dx, pts.first.dy);
      for (int i = 1; i < pts.length; i++) {
        path.lineTo(pts[i].dx, pts[i].dy);
      }
      canvas.drawPath(path, paint);
    }

    final picture = recorder.endRecording();
    final img = await picture.toImage(targetSize, targetSize);
    final byteData = await img.toByteData(format: ui.ImageByteFormat.rawRgba);
    if (byteData == null) return List.filled(784, 0.0);
    final pixels = byteData.buffer.asUint8List();
    final result = List<double>.filled(784, 0.0);
    for (int i = 0; i < 784; i++) {
      result[i] = pixels[i * 4] / 255.0;
    }
    return result;
  }

  Future<List<List<double>>> toPixelGrid() async {
    final flat = await toPixelArray();
    return List.generate(28, (r) => flat.sublist(r * 28, (r + 1) * 28));
  }

  Future<List<List<double>>> toRawPixelGrid() async {
    final flat = await toRawPixelArray();
    return List.generate(28, (r) => flat.sublist(r * 28, (r + 1) * 28));
  }
}

// ================================================================
// Canvas Widget
// ================================================================

class DrawingCanvas extends StatelessWidget {
  final DrawingController controller;
  final double size;
  final bool showGrid;

  const DrawingCanvas({
    super.key,
    required this.controller,
    this.size = 280,
    this.showGrid = true,
  });

  @override
  Widget build(BuildContext context) {
    controller.canvasSize = size;
    return Container(
      width: size,
      height: size,
      decoration: BoxDecoration(
        color: Colors.black,
        border: Border.all(color: AppTheme.border, width: 1),
      ),
      child: GestureDetector(
        onPanStart: (d) {
          final p = d.localPosition;
          controller.startStroke(Offset(p.dx.clamp(0, size), p.dy.clamp(0, size)));
        },
        onPanUpdate: (d) {
          final p = d.localPosition;
          controller.addPoint(Offset(p.dx.clamp(0, size), p.dy.clamp(0, size)));
        },
        onPanEnd: (_) => controller.endStroke(),
        child: ListenableBuilder(
          listenable: controller,
          builder: (_, __) => CustomPaint(
            size: Size(size, size),
            painter: _CanvasPainter(
              strokes: controller.absoluteStrokes(size),
              currentStroke: controller.absoluteCurrentStroke(size),
              canvasSize: size,
              showGrid: showGrid,
            ),
          ),
        ),
      ),
    );
  }
}

class _CanvasPainter extends CustomPainter {
  final List<List<Offset>> strokes;
  final List<Offset> currentStroke;
  final double canvasSize;
  final bool showGrid;

  _CanvasPainter({required this.strokes, required this.currentStroke, required this.canvasSize, required this.showGrid});

  @override
  void paint(Canvas canvas, Size size) {
    if (showGrid) {
      final gp = Paint()..color = const Color(0xFF1A1A1A)..strokeWidth = 0.5;
      final cell = size.width / 28;
      for (int i = 0; i <= 28; i++) {
        canvas.drawLine(Offset(i * cell, 0), Offset(i * cell, size.height), gp);
        canvas.drawLine(Offset(0, i * cell), Offset(size.width, i * cell), gp);
      }
    }

    final paint = Paint()
      ..color = Colors.white
      ..strokeWidth = size.width / 10
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..style = PaintingStyle.stroke;

    for (final stroke in [...strokes, if (currentStroke.isNotEmpty) currentStroke]) {
      if (stroke.isEmpty) continue;
      if (stroke.length == 1) {
        canvas.drawCircle(stroke.first, paint.strokeWidth / 2, paint..style = PaintingStyle.fill);
        paint.style = PaintingStyle.stroke;
        continue;
      }
      final path = Path()..moveTo(stroke.first.dx, stroke.first.dy);
      for (int i = 1; i < stroke.length; i++) {
        if (i < stroke.length - 1) {
          final mid = Offset((stroke[i].dx + stroke[i+1].dx) / 2, (stroke[i].dy + stroke[i+1].dy) / 2);
          path.quadraticBezierTo(stroke[i].dx, stroke[i].dy, mid.dx, mid.dy);
        } else {
          path.lineTo(stroke[i].dx, stroke[i].dy);
        }
      }
      canvas.drawPath(path, paint);
    }
  }

  @override
  bool shouldRepaint(covariant _CanvasPainter old) => true;
}
