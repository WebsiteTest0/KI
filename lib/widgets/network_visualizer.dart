import 'package:flutter/material.dart';
import '../theme/app_theme.dart';
import '../models/neural_network.dart';

class NetworkVisualizer extends StatelessWidget {
  final ForwardPassResult? result;
  final NeuralNetwork network;
  final double animationPhase;
  final List<int> displayCounts;

  const NetworkVisualizer({
    super.key,
    required this.network,
    this.result,
    this.animationPhase = 0.0,
    this.displayCounts = const [10, 16, 16, 10],
  });

  @override
  Widget build(BuildContext context) {
    return CustomPaint(
      painter: _NetworkPainter(
        architecture: network.architecture,
        displayCounts: displayCounts,
        result: result,
        phase: animationPhase,
      ),
      size: Size.infinite,
    );
  }
}

class _NetworkPainter extends CustomPainter {
  final List<int> architecture;
  final List<int> displayCounts;
  final ForwardPassResult? result;
  final double phase;

  static const _layerLabels = ['Input', 'Hidden 1', 'Hidden 2', 'Output'];
  static const _layerSublabels = ['784', '128 (ReLU)', '64 (ReLU)', '10 (Softmax)'];

  _NetworkPainter({required this.architecture, required this.displayCounts, this.result, required this.phase});

  @override
  void paint(Canvas canvas, Size size) {
    final layerCount = displayCounts.length;
    final hPad = 60.0;
    final vPad = 50.0;
    final usableW = size.width - hPad * 2;
    final usableH = size.height - vPad * 2;
    final layerSpacing = usableW / (layerCount - 1);

    final positions = <List<Offset>>[];
    for (int l = 0; l < layerCount; l++) {
      final n = displayCounts[l];
      final x = hPad + layerSpacing * l;
      final neuronSpacing = usableH / (n + 1);
      final pos = <Offset>[];
      for (int i = 0; i < n; i++) {
        pos.add(Offset(x, vPad + neuronSpacing * (i + 1)));
      }
      positions.add(pos);
    }

    // Verbindungen
    for (int l = 0; l < layerCount - 1; l++) {
      final fromPos = positions[l];
      final toPos = positions[l + 1];
      final connectionAlpha = (phase - (l + 0.5)).clamp(0.0, 1.0);

      for (int i = 0; i < fromPos.length; i++) {
        for (int j = 0; j < toPos.length; j++) {
          double lineAlpha = 0.06;
          Color lineColor = AppTheme.dimmed;

          if (result != null && connectionAlpha > 0) {
            final toActual = _mapIndex(j, displayCounts[l + 1], architecture[l + 1]);
            if (l + 1 < result!.activations.length && toActual < result!.activations[l + 1].length) {
              final act = result!.activations[l + 1][toActual].abs().clamp(0.0, 1.0);
              lineAlpha = (0.03 + act * 0.3) * connectionAlpha;
              if (act > 0.3) lineColor = AppTheme.white;
            }
          }

          canvas.drawLine(fromPos[i], toPos[j],
              Paint()..color = lineColor.withValues(alpha: lineAlpha)..strokeWidth = 1.2);
        }
      }
    }

    // Neuronen
    for (int l = 0; l < layerCount; l++) {
      final pos = positions[l];
      final isOutput = l == layerCount - 1;
      final layerPhase = (phase - l).clamp(0.0, 1.0);
      final neuronRadius = isOutput ? 16.0 : (l == 0 ? 6.0 : 10.0);

      if (architecture[l] > displayCounts[l]) {
        final lastPos = pos.last;
        _drawText(canvas, '⋮', Offset(lastPos.dx, lastPos.dy + neuronRadius + 10), AppTheme.dimmed, 16, fontWeight: FontWeight.w300);
        _drawText(canvas, '${architecture[l]}', Offset(lastPos.dx, lastPos.dy + neuronRadius + 28), AppTheme.dimmed, 10);
      }

      for (int i = 0; i < pos.length; i++) {
        final p = pos[i];
        final actualIdx = _mapIndex(i, displayCounts[l], architecture[l]);
        double act = 0.0;
        if (result != null && l < result!.activations.length && actualIdx < result!.activations[l].length) {
          act = result!.activations[l][actualIdx].clamp(0.0, 1.0);
        }

        final effectiveAct = act * layerPhase;

        if (effectiveAct > 0.15) {
          canvas.drawCircle(p, neuronRadius + 8,
              Paint()..color = AppTheme.white.withValues(alpha: effectiveAct * 0.2)..maskFilter = const MaskFilter.blur(BlurStyle.normal, 10));
        }

        final fillBrightness = (effectiveAct * 255).round().clamp(8, 255);
        canvas.drawCircle(p, neuronRadius, Paint()..color = Color.fromARGB(255, fillBrightness, fillBrightness, fillBrightness));
        canvas.drawCircle(p, neuronRadius,
            Paint()..color = (effectiveAct > 0.3 ? AppTheme.white.withValues(alpha: 0.8) : AppTheme.dimmed.withValues(alpha: 0.5))..style = PaintingStyle.stroke..strokeWidth = 1.5);

        if (isOutput) {
          _drawText(canvas, '$i', p, effectiveAct > 0.5 ? AppTheme.black : AppTheme.light, 12, fontWeight: FontWeight.w700);

          if (result != null && layerPhase >= 1.0 && i == result!.prediction) {
            canvas.drawCircle(p, neuronRadius + 6,
                Paint()..color = AppTheme.white..style = PaintingStyle.stroke..strokeWidth = 2.5);
            _drawText(canvas, '${result!.confidence.toStringAsFixed(1)}%',
                Offset(p.dx + neuronRadius + 14, p.dy), AppTheme.white, 11, fontWeight: FontWeight.w600, align: TextAlign.left);
          }
        }
      }

      final labelX = hPad + layerSpacing * l;
      _drawText(canvas, _layerLabels[l], Offset(labelX, 16), AppTheme.light, 11, fontWeight: FontWeight.w600);
      _drawText(canvas, _layerSublabels[l], Offset(labelX, 30), AppTheme.dimmed, 9);
    }
  }

  int _mapIndex(int displayIdx, int displayCount, int actualCount) {
    if (displayCount >= actualCount) return displayIdx;
    return (displayIdx * (actualCount - 1) / (displayCount - 1)).round();
  }

  void _drawText(Canvas canvas, String text, Offset center, Color color, double fontSize,
      {FontWeight fontWeight = FontWeight.normal, TextAlign align = TextAlign.center}) {
    final tp = TextPainter(
      text: TextSpan(text: text, style: TextStyle(color: color, fontSize: fontSize, fontWeight: fontWeight)),
      textDirection: TextDirection.ltr,
      textAlign: align,
    );
    tp.layout();
    final offset = align == TextAlign.left
        ? Offset(center.dx, center.dy - tp.height / 2)
        : Offset(center.dx - tp.width / 2, center.dy - tp.height / 2);
    tp.paint(canvas, offset);
  }

  @override
  bool shouldRepaint(covariant _NetworkPainter old) => old.phase != phase || old.result != result;
}

// ================================================================
// Feature Visualisierung — Hidden Layer 2 effektive Rezeptivfelder
// ================================================================

class FeatureVisualization extends StatelessWidget {
  final NeuralNetwork network;
  final ForwardPassResult result;
  final int topN;

  const FeatureVisualization({super.key, required this.network, required this.result, this.topN = 6});

  @override
  Widget build(BuildContext context) {
    if (network.layers.length < 2) return const SizedBox.shrink();

    final layer1 = network.layers[0]; // 784 → 128
    final layer2 = network.layers[1]; // 128 → 64

    if (layer1.inputSize != 784) return const SizedBox.shrink();

    // Hidden Layer 2 Aktivierungen (Index 2: [input, h1, h2, output])
    final activations = result.activations[2];

    final indexed = List.generate(activations.length, (i) => MapEntry(i, activations[i]));
    indexed.sort((a, b) => b.value.compareTo(a.value));
    final topNeurons = indexed.take(topN).toList();

    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Text('AKTIVSTE MERKMALE (HIDDEN LAYER 2)',
            style: TextStyle(color: AppTheme.mid, fontSize: 10, letterSpacing: 1.5, fontWeight: FontWeight.w500)),
        const SizedBox(height: 4),
        const Text('Effektive Rezeptivfelder — welche Bildregionen aktivieren jedes Neuron',
            style: TextStyle(color: AppTheme.dimmed, fontSize: 10)),
        const SizedBox(height: 12),
        Wrap(
          spacing: 10,
          runSpacing: 10,
          children: topNeurons.map((entry) {
            final neuronIdx = entry.key;
            final activation = entry.value;

            // Effektives Rezeptivfeld: Σ_k W1[pixel][k] * W2[k][j]
            final effectiveWeights = List<double>.filled(784, 0.0);
            for (int pixel = 0; pixel < 784; pixel++) {
              double sum = 0.0;
              for (int k = 0; k < layer1.outputSize; k++) {
                sum += layer1.weights[pixel][k] * layer2.weights[k][neuronIdx];
              }
              effectiveWeights[pixel] = sum;
            }

            double maxAbs = 0;
            for (final w in effectiveWeights) {
              if (w.abs() > maxAbs) maxAbs = w.abs();
            }

            return Column(
              children: [
                Container(
                  width: 64, height: 64,
                  decoration: BoxDecoration(
                    border: Border.all(
                      color: activation > 0.3 ? AppTheme.white : AppTheme.border,
                      width: activation > 0.3 ? 1.5 : 0.5,
                    ),
                  ),
                  child: CustomPaint(painter: _WeightPatternPainter(weights: effectiveWeights, maxWeight: maxAbs)),
                ),
                const SizedBox(height: 3),
                Text('N#$neuronIdx', style: const TextStyle(color: AppTheme.dimmed, fontSize: 8, fontFamily: 'RobotoMono')),
                Text(
                  activation > 0.01 ? '${(activation * 100).toStringAsFixed(0)}%' : '~0%',
                  style: TextStyle(
                    color: activation > 0.3 ? AppTheme.white : AppTheme.dimmed,
                    fontSize: 9, fontFamily: 'RobotoMono',
                    fontWeight: activation > 0.3 ? FontWeight.w600 : FontWeight.normal,
                  ),
                ),
              ],
            );
          }).toList(),
        ),
      ],
    );
  }
}

class _WeightPatternPainter extends CustomPainter {
  final List<double> weights;
  final double maxWeight;

  _WeightPatternPainter({required this.weights, required this.maxWeight});

  @override
  void paint(Canvas canvas, Size size) {
    final cw = size.width / 28;
    final ch = size.height / 28;
    for (int r = 0; r < 28; r++) {
      for (int c = 0; c < 28; c++) {
        final w = weights[r * 28 + c];
        final normalized = maxWeight > 0 ? (w / maxWeight).clamp(-1.0, 1.0) : 0.0;
        final brightness = ((normalized + 1) / 2 * 255).round().clamp(0, 255);
        canvas.drawRect(Rect.fromLTWH(c * cw, r * ch, cw + 0.5, ch + 0.5),
            Paint()..color = Color.fromARGB(255, brightness, brightness, brightness));
      }
    }
  }

  @override
  bool shouldRepaint(covariant _WeightPatternPainter old) => old.weights != weights;
}
