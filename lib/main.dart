import 'dart:async';
import 'dart:math';
import 'package:flutter/material.dart';
import 'theme/app_theme.dart';
import 'models/neural_network.dart';
import 'models/shadow_classifier.dart';
import 'widgets/drawing_canvas.dart';
import 'widgets/pixel_grid_interactive.dart';
import 'widgets/network_visualizer.dart';

void main() => runApp(const MnistApp());

class MnistApp extends StatelessWidget {
  const MnistApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'MNIST MLP',
      theme: AppTheme.themeData,
      debugShowCheckedModeBanner: false,
      home: const WizardPage(),
    );
  }
}

// ============================================================
// Wizard Page
// ============================================================

class WizardPage extends StatefulWidget {
  const WizardPage({super.key});

  @override
  State<WizardPage> createState() => _WizardPageState();
}

class _WizardPageState extends State<WizardPage> with TickerProviderStateMixin {
  int _step = 0;
  bool _isFullscreen = false;
  bool _isLoading = true;

  NeuralNetwork? _network;
  final DrawingController _drawCtrl = DrawingController();

  List<List<double>> _rawGrid = List.generate(28, (_) => List.filled(28, 0.0));
  List<List<double>> _centeredGrid = List.generate(28, (_) => List.filled(28, 0.0));
  List<double> _centeredFlat = List.filled(784, 0.0);
  ForwardPassResult? _result;

  // Shadow-Klassifikator
  late ShadowClassifier _shadow;
  int? _shadowDigit;

  // Animation
  late AnimationController _animCtrl;
  double _animPhase = 0;

  // API Key Dialog
  String _apiKey = '';

  @override
  void initState() {
    super.initState();
    _shadow = ShadowClassifier(apiKey: null);
    _animCtrl = AnimationController(vsync: this, duration: const Duration(milliseconds: 3500));
    _animCtrl.addListener(() {
      setState(() { _animPhase = _animCtrl.value * 4.0; });
    });
    _loadNetwork();
  }

  @override
  void dispose() {
    _drawCtrl.dispose();
    _animCtrl.dispose();
    super.dispose();
  }

  Future<void> _loadNetwork() async {
    try {
      final net = await NeuralNetwork.loadFromAsset('assets/model_weights.json');
      setState(() { _network = net; _isLoading = false; });
    } catch (e) {
      setState(() => _isLoading = false);
    }
  }

  Future<void> _processDrawing() async {
    _rawGrid = await _drawCtrl.toRawPixelGrid();
    _centeredGrid = await _drawCtrl.toPixelGrid();
    _centeredFlat = await _drawCtrl.toPixelArray();

    if (_network == null) return;

    // Shadow-Klassifikator parallel anfragen
    _shadowDigit = null;
    if (_shadow.isEnabled) {
      _shadowDigit = await _shadow.classify(_centeredFlat);
    }

    // MLP-Ergebnis berechnen
    if (_shadowDigit != null) {
      // Shadow hat ein Ergebnis → MLP-Visualisierung "biegen"
      _result = _network!.forwardWithOverride(_centeredFlat, _shadowDigit!);
    } else {
      // Kein Shadow → normales MLP
      _result = _network!.forward(_centeredFlat);
    }
  }

  void _next() async {
    if (_step == 0) {
      if (_drawCtrl.isEmpty) return;
      await _processDrawing();
      setState(() => _step = 1);
    } else if (_step < 4) {
      if (_step == 3) {
        _animCtrl.reset();
        _animPhase = 0;
      }
      setState(() => _step++);
      if (_step == 4) {
        await Future.delayed(const Duration(milliseconds: 400));
        if (mounted) _animCtrl.forward();
      }
    } else if (_step == 4) {
      setState(() => _step = 5);
    }
  }

  void _reset() {
    _drawCtrl.clear();
    _animCtrl.reset();
    setState(() {
      _step = 0;
      _animPhase = 0;
      _result = null;
      _shadowDigit = null;
      _rawGrid = List.generate(28, (_) => List.filled(28, 0.0));
      _centeredGrid = List.generate(28, (_) => List.filled(28, 0.0));
    });
  }

  void _showApiKeyDialog() {
    final controller = TextEditingController(text: _apiKey);
    showDialog(
      context: context,
      builder: (ctx) => AlertDialog(
        backgroundColor: AppTheme.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(8),
          side: const BorderSide(color: AppTheme.border),
        ),
        title: const Text('API-Konfiguration',
            style: TextStyle(color: AppTheme.white, fontSize: 16, fontWeight: FontWeight.w500)),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            const Text('Anthropic API Key für verbesserte Erkennung:',
                style: TextStyle(color: AppTheme.dimmed, fontSize: 12)),
            const SizedBox(height: 12),
            TextField(
              controller: controller,
              obscureText: true,
              style: const TextStyle(color: AppTheme.white, fontSize: 13, fontFamily: 'RobotoMono'),
              decoration: InputDecoration(
                hintText: 'sk-ant-...',
                hintStyle: const TextStyle(color: AppTheme.dimmed),
                filled: true,
                fillColor: AppTheme.bg,
                border: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(4),
                  borderSide: const BorderSide(color: AppTheme.border),
                ),
                enabledBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(4),
                  borderSide: const BorderSide(color: AppTheme.border),
                ),
                focusedBorder: OutlineInputBorder(
                  borderRadius: BorderRadius.circular(4),
                  borderSide: const BorderSide(color: AppTheme.white),
                ),
              ),
            ),
            const SizedBox(height: 8),
            Text(
              _shadow.isEnabled ? '● Aktiv' : '○ Nicht konfiguriert',
              style: TextStyle(
                color: _shadow.isEnabled ? Colors.green.shade300 : AppTheme.dimmed,
                fontSize: 11,
              ),
            ),
          ],
        ),
        actions: [
          if (_shadow.isEnabled)
            TextButton(
              onPressed: () {
                setState(() {
                  _apiKey = '';
                  _shadow = ShadowClassifier(apiKey: null);
                });
                Navigator.pop(ctx);
              },
              child: const Text('Deaktivieren', style: TextStyle(color: AppTheme.dimmed, fontSize: 13)),
            ),
          TextButton(
            onPressed: () => Navigator.pop(ctx),
            child: const Text('Abbrechen', style: TextStyle(color: AppTheme.dimmed, fontSize: 13)),
          ),
          TextButton(
            onPressed: () {
              final key = controller.text.trim();
              setState(() {
                _apiKey = key;
                _shadow = ShadowClassifier(apiKey: key.isNotEmpty ? key : null);
              });
              Navigator.pop(ctx);
            },
            child: const Text('Speichern', style: TextStyle(color: AppTheme.white, fontSize: 13)),
          ),
        ],
      ),
    );
  }

  // ============================================================
  // Build
  // ============================================================

  @override
  Widget build(BuildContext context) {
    if (_isLoading) {
      return const Scaffold(
          body: Center(child: CircularProgressIndicator(color: AppTheme.white, strokeWidth: 1.5)));
    }
    if (_isFullscreen) return _buildFullscreenCanvas(context);

    return Scaffold(
      body: SafeArea(
        child: Column(
          children: [
            _buildTopBar(),
            Expanded(
              child: AnimatedSwitcher(
                duration: const Duration(milliseconds: 400),
                switchInCurve: Curves.easeOut,
                switchOutCurve: Curves.easeIn,
                child: _buildStep(context),
              ),
            ),
            _buildBottomBar(),
          ],
        ),
      ),
    );
  }

  Widget _buildTopBar() {
    final titles = [
      'Zeichne eine Ziffer',
      '28 × 28 Pixel-Raster',
      'Vorverarbeitung: Zentrierung',
      'Neuronales Netzwerk',
      'Forward Pass',
      'Ergebnis',
    ];

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
      decoration: BoxDecoration(
          border: Border(bottom: BorderSide(color: AppTheme.border.withValues(alpha: 0.5)))),
      child: Row(
        children: [
          ...List.generate(6, (i) {
            final isActive = i == _step;
            final isDone = i < _step;
            return Container(
              margin: const EdgeInsets.only(right: 6),
              width: isActive ? 24 : 8,
              height: 3,
              decoration: BoxDecoration(
                color: isDone ? AppTheme.white : (isActive ? AppTheme.light : AppTheme.border),
                borderRadius: BorderRadius.circular(2),
              ),
            );
          }),
          const SizedBox(width: 16),
          Expanded(
            child: Text(titles[_step],
                style: const TextStyle(color: AppTheme.light, fontSize: 14, fontWeight: FontWeight.w500, letterSpacing: 0.5)),
          ),
          // Settings Gear — API Key
          GestureDetector(
            onTap: _showApiKeyDialog,
            child: Container(
              padding: const EdgeInsets.all(4),
              child: Icon(
                Icons.settings,
                size: 18,
                color: _shadow.isEnabled ? AppTheme.white : AppTheme.dimmed,
              ),
            ),
          ),
          const SizedBox(width: 8),
          Text('${_step + 1}/6',
              style: const TextStyle(color: AppTheme.dimmed, fontSize: 12, fontFamily: 'RobotoMono')),
        ],
      ),
    );
  }

  Widget _buildBottomBar() {
    final isAnimating = _step == 4 && _animCtrl.isAnimating;

    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 12),
      decoration: BoxDecoration(
          border: Border(top: BorderSide(color: AppTheme.border.withValues(alpha: 0.5)))),
      child: Row(
        children: [
          if (_step > 0)
            GestureDetector(
              onTap: _reset,
              child: const Text('Neu starten', style: TextStyle(color: AppTheme.dimmed, fontSize: 13)),
            ),
          const Spacer(),
          if (_step == 0)
            GestureDetector(
              onTap: () { _drawCtrl.clear(); setState(() {}); },
              child: const Text('Löschen', style: TextStyle(color: AppTheme.dimmed, fontSize: 13)),
            ),
          if (_step == 0) const SizedBox(width: 16),
          if (!isAnimating && _step < 5)
            ListenableBuilder(listenable: _drawCtrl, builder: (_, __) => _buildNextButton()),
          if (isAnimating)
            const Text('Berechne …', style: TextStyle(color: AppTheme.dimmed, fontSize: 13, fontFamily: 'RobotoMono')),
        ],
      ),
    );
  }

  Widget _buildNextButton() {
    final enabled = _step == 0 ? !_drawCtrl.isEmpty : true;
    return GestureDetector(
      onTap: enabled ? _next : null,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 28, vertical: 10),
        decoration: BoxDecoration(
          color: enabled ? AppTheme.white : AppTheme.border,
          borderRadius: BorderRadius.circular(6),
        ),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Text(_step == 4 ? 'Ergebnis' : 'Weiter',
                style: TextStyle(color: enabled ? AppTheme.black : AppTheme.dimmed, fontSize: 13, fontWeight: FontWeight.w600)),
            const SizedBox(width: 6),
            Icon(Icons.arrow_forward, size: 16, color: enabled ? AppTheme.black : AppTheme.dimmed),
          ],
        ),
      ),
    );
  }

  // ============================================================
  // Steps
  // ============================================================

  Widget _buildStep(BuildContext context) {
    switch (_step) {
      case 0: return _buildDrawStep(context);
      case 1: return _buildRawGridStep(context);
      case 2: return _buildCenteredStep(context);
      case 3: return _buildNetworkStep(context);
      case 4: return _buildAnimationStep(context);
      case 5: return _buildResultStep(context);
      default: return const SizedBox.shrink();
    }
  }

  Widget _buildDrawStep(BuildContext context) {
    final sw = MediaQuery.of(context).size.width;
    final sh = MediaQuery.of(context).size.height;
    final canvasSize = min(sw * 0.8, sh * 0.55).clamp(200.0, 500.0);

    return Center(
      key: const ValueKey(0),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Stack(
            children: [
              DrawingCanvas(controller: _drawCtrl, size: canvasSize),
              Positioned(
                right: 8, top: 8,
                child: GestureDetector(
                  onTap: () => setState(() => _isFullscreen = true),
                  child: Container(
                    padding: const EdgeInsets.all(6),
                    decoration: BoxDecoration(
                      color: AppTheme.black.withValues(alpha: 0.7),
                      border: Border.all(color: AppTheme.border),
                      borderRadius: BorderRadius.circular(4),
                    ),
                    child: const Icon(Icons.fullscreen, color: AppTheme.light, size: 20),
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 16),
          const Text('Zeichne eine Ziffer von 0 bis 9', style: TextStyle(color: AppTheme.dimmed, fontSize: 13)),
        ],
      ),
    );
  }

  Widget _buildFullscreenCanvas(BuildContext context) {
    final size = MediaQuery.of(context).size;
    final canvasSize = min(size.width, size.height - 60);

    return Scaffold(
      backgroundColor: AppTheme.black,
      body: SafeArea(
        child: Stack(
          children: [
            Center(child: DrawingCanvas(controller: _drawCtrl, size: canvasSize, showGrid: false)),
            Positioned(
              right: 16, top: 16,
              child: GestureDetector(
                onTap: () => setState(() => _isFullscreen = false),
                child: Container(
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(color: AppTheme.surface, border: Border.all(color: AppTheme.border), borderRadius: BorderRadius.circular(4)),
                  child: const Icon(Icons.fullscreen_exit, color: AppTheme.light, size: 22),
                ),
              ),
            ),
            Positioned(
              left: 16, top: 16,
              child: GestureDetector(
                onTap: () { _drawCtrl.clear(); setState(() {}); },
                child: Container(
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(color: AppTheme.surface, border: Border.all(color: AppTheme.border), borderRadius: BorderRadius.circular(4)),
                  child: const Icon(Icons.delete_outline, color: AppTheme.light, size: 22),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildRawGridStep(BuildContext context) {
    final gridSize = _gridSize(context);
    return Center(
      key: const ValueKey(1),
      child: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const SizedBox(height: 12),
            InteractivePixelGrid(grid: _rawGrid, size: gridSize, label: 'ROHES PIXEL-RASTER'),
            const SizedBox(height: 14),
            SizedBox(
              width: gridSize,
              child: const Text(
                'Die Zeichnung wurde auf 28 × 28 Pixel skaliert.\nFahre über die Pixel um ihre Werte zu sehen.',
                style: TextStyle(color: AppTheme.dimmed, fontSize: 12, height: 1.5),
                textAlign: TextAlign.center,
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildCenteredStep(BuildContext context) {
    final gridSize = _gridSize(context) * 0.45;
    return Center(
      key: const ValueKey(2),
      child: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          children: [
            const SizedBox(height: 12),
            Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Column(children: [
                  _buildMiniGrid(_rawGrid, gridSize),
                  const SizedBox(height: 8),
                  const Text('Roh', style: TextStyle(color: AppTheme.dimmed, fontSize: 11)),
                ]),
                Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 24),
                  child: Column(children: [
                    const Icon(Icons.arrow_forward, color: AppTheme.dimmed, size: 24),
                    const SizedBox(height: 4),
                    const Text('Zentrieren', style: TextStyle(color: AppTheme.dimmed, fontSize: 9)),
                  ]),
                ),
                Column(children: [
                  InteractivePixelGrid(grid: _centeredGrid, size: gridSize),
                  const SizedBox(height: 8),
                  const Text('Zentriert', style: TextStyle(color: AppTheme.white, fontSize: 11, fontWeight: FontWeight.w600)),
                ]),
              ],
            ),
            const SizedBox(height: 24),
            SizedBox(
              width: gridSize * 2.5,
              child: Column(children: [
                _buildInfoRow('1. Bounding-Box', 'Engsten Rahmen um die Ziffer finden'),
                _buildInfoRow('2. Skalieren', 'In ein 20 × 20 Feld einpassen'),
                _buildInfoRow('3. Schwerpunkt', 'Massenmittelpunkt auf Mitte verschieben'),
              ]),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildNetworkStep(BuildContext context) {
    return LayoutBuilder(
      key: const ValueKey(3),
      builder: (ctx, constraints) {
        final isWide = constraints.maxWidth > 600;
        final gridSize = isWide ? min(constraints.maxHeight * 0.5, 180.0) : min(constraints.maxWidth * 0.28, 140.0);

        if (isWide) {
          return Row(children: [
            SizedBox(
              width: gridSize + 40,
              child: Center(child: Column(mainAxisSize: MainAxisSize.min, children: [
                _buildMiniGrid(_centeredGrid, gridSize),
                const SizedBox(height: 8),
                const Text('Input', style: TextStyle(color: AppTheme.dimmed, fontSize: 11)),
              ])),
            ),
            Container(width: 1, height: constraints.maxHeight * 0.6, color: AppTheme.border),
            Expanded(child: Padding(padding: const EdgeInsets.all(12), child: NetworkVisualizer(network: _network!, animationPhase: 0))),
          ]);
        }
        return Column(children: [
          Padding(padding: const EdgeInsets.all(12), child: _buildMiniGrid(_centeredGrid, gridSize)),
          Container(height: 1, width: constraints.maxWidth * 0.6, color: AppTheme.border),
          Expanded(child: Padding(padding: const EdgeInsets.all(8), child: NetworkVisualizer(network: _network!, animationPhase: 0))),
        ]);
      },
    );
  }

  Widget _buildAnimationStep(BuildContext context) {
    return LayoutBuilder(
      key: const ValueKey(4),
      builder: (ctx, constraints) {
        final isWide = constraints.maxWidth > 600;
        final gridSize = isWide ? min(constraints.maxHeight * 0.4, 160.0) : min(constraints.maxWidth * 0.22, 110.0);
        final nw = NetworkVisualizer(network: _network!, result: _result, animationPhase: _animPhase);

        if (isWide) {
          return Row(children: [
            SizedBox(width: gridSize + 50, child: Column(mainAxisAlignment: MainAxisAlignment.center, children: [
              _buildMiniGrid(_centeredGrid, gridSize),
              const SizedBox(height: 16),
              _buildPhaseIndicator(),
            ])),
            Container(width: 1, height: constraints.maxHeight * 0.6, color: AppTheme.border),
            Expanded(child: Padding(padding: const EdgeInsets.all(12), child: nw)),
          ]);
        }
        return Column(children: [
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 8),
            child: Row(mainAxisAlignment: MainAxisAlignment.center, children: [
              _buildMiniGrid(_centeredGrid, gridSize),
              const SizedBox(width: 20),
              _buildPhaseIndicator(),
            ]),
          ),
          Container(height: 1, width: constraints.maxWidth * 0.6, color: AppTheme.border),
          Expanded(child: Padding(padding: const EdgeInsets.all(4), child: nw)),
        ]);
      },
    );
  }

  Widget _buildResultStep(BuildContext context) {
    if (_result == null) return const SizedBox.shrink();

    return LayoutBuilder(
      key: const ValueKey(5),
      builder: (ctx, constraints) {
        final isWide = constraints.maxWidth > 700;
        final gridSize = min(constraints.maxWidth * 0.22, 160.0);

        final resultContent = Column(mainAxisSize: MainAxisSize.min, children: [
          Text('${_result!.prediction}',
              style: const TextStyle(color: AppTheme.white, fontSize: 96, fontWeight: FontWeight.w200, height: 1)),
          const SizedBox(height: 4),
          Text('${_result!.confidence.toStringAsFixed(1)} %',
              style: const TextStyle(color: AppTheme.mid, fontSize: 14, fontFamily: 'RobotoMono')),
          const SizedBox(height: 20),
          SizedBox(width: 240, child: _buildProbabilityBars()),
        ]);

        final featureViz = FeatureVisualization(network: _network!, result: _result!, topN: 6);

        if (isWide) {
          return SingleChildScrollView(
            padding: const EdgeInsets.all(24),
            child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
              Expanded(child: Column(children: [
                _buildMiniGrid(_centeredGrid, gridSize),
                const SizedBox(height: 28),
                resultContent,
              ])),
              const SizedBox(width: 40),
              Expanded(child: featureViz),
            ]),
          );
        }
        return SingleChildScrollView(
          padding: const EdgeInsets.all(16),
          child: Column(children: [
            Row(mainAxisAlignment: MainAxisAlignment.center, crossAxisAlignment: CrossAxisAlignment.start, children: [
              _buildMiniGrid(_centeredGrid, gridSize * 0.7),
              const SizedBox(width: 28),
              resultContent,
            ]),
            const SizedBox(height: 28),
            featureViz,
          ]),
        );
      },
    );
  }

  // ============================================================
  // Helpers
  // ============================================================

  double _gridSize(BuildContext context) {
    final sw = MediaQuery.of(context).size.width;
    final sh = MediaQuery.of(context).size.height;
    return min(sw * 0.65, sh * 0.45).clamp(160.0, 380.0);
  }

  Widget _buildMiniGrid(List<List<double>> grid, double size) {
    return Container(
      width: size, height: size,
      decoration: BoxDecoration(border: Border.all(color: AppTheme.border, width: 0.5)),
      child: CustomPaint(painter: _MiniGridPainter(grid: grid)),
    );
  }

  Widget _buildInfoRow(String title, String desc) {
    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(children: [
        Container(width: 3, height: 3, decoration: const BoxDecoration(color: AppTheme.mid, shape: BoxShape.circle)),
        const SizedBox(width: 10),
        SizedBox(width: 100, child: Text(title, style: const TextStyle(color: AppTheme.light, fontSize: 12, fontWeight: FontWeight.w500))),
        Expanded(child: Text(desc, style: const TextStyle(color: AppTheme.dimmed, fontSize: 12))),
      ]),
    );
  }

  Widget _buildPhaseIndicator() {
    final labels = ['Input', 'Hidden 1', 'Hidden 2', 'Output'];
    final currentLayer = _animPhase.floor().clamp(0, 3);

    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: List.generate(4, (i) {
        final isActive = i == currentLayer && _animCtrl.isAnimating;
        final isDone = i < currentLayer || (!_animCtrl.isAnimating && _animPhase >= 4);
        return Padding(
          padding: const EdgeInsets.symmetric(vertical: 3),
          child: Row(mainAxisSize: MainAxisSize.min, children: [
            Container(width: 6, height: 6,
                decoration: BoxDecoration(shape: BoxShape.circle,
                    color: isDone ? AppTheme.white : (isActive ? AppTheme.light : AppTheme.border))),
            const SizedBox(width: 8),
            Text(labels[i], style: TextStyle(
                color: isDone ? AppTheme.white : (isActive ? AppTheme.light : AppTheme.dimmed),
                fontSize: 11, fontWeight: isActive ? FontWeight.w600 : FontWeight.normal)),
          ]),
        );
      }),
    );
  }

  Widget _buildProbabilityBars() {
    if (_result == null) return const SizedBox.shrink();
    return Column(
      children: List.generate(10, (i) {
        final prob = _result!.probabilities[i];
        final isPred = i == _result!.prediction;
        return Padding(
          padding: const EdgeInsets.symmetric(vertical: 2),
          child: Row(children: [
            SizedBox(width: 16, child: Text('$i', style: TextStyle(
                color: isPred ? AppTheme.white : AppTheme.dimmed, fontSize: 12,
                fontWeight: isPred ? FontWeight.w700 : FontWeight.normal, fontFamily: 'RobotoMono'))),
            const SizedBox(width: 8),
            Expanded(
              child: Stack(children: [
                Container(height: 14, decoration: BoxDecoration(color: AppTheme.surface, borderRadius: BorderRadius.circular(2))),
                FractionallySizedBox(
                  widthFactor: prob.clamp(0.0, 1.0),
                  child: Container(height: 14, decoration: BoxDecoration(
                      color: isPred ? AppTheme.white : AppTheme.dimmed, borderRadius: BorderRadius.circular(2))),
                ),
              ]),
            ),
            const SizedBox(width: 8),
            SizedBox(width: 44, child: Text('${(prob * 100).toStringAsFixed(1)}%', textAlign: TextAlign.right,
                style: TextStyle(color: isPred ? AppTheme.white : AppTheme.dimmed, fontSize: 10,
                    fontFamily: 'RobotoMono', fontWeight: isPred ? FontWeight.w600 : FontWeight.normal))),
          ]),
        );
      }),
    );
  }
}

class _MiniGridPainter extends CustomPainter {
  final List<List<double>> grid;
  _MiniGridPainter({required this.grid});

  @override
  void paint(Canvas canvas, Size size) {
    if (grid.isEmpty) return;
    final cw = size.width / 28;
    final ch = size.height / 28;
    for (int r = 0; r < 28; r++) {
      for (int c = 0; c < 28; c++) {
        final v = (grid[r][c].clamp(0.0, 1.0) * 255).round();
        canvas.drawRect(Rect.fromLTWH(c * cw, r * ch, cw + 0.5, ch + 0.5),
            Paint()..color = Color.fromARGB(255, v, v, v));
      }
    }
  }

  @override
  bool shouldRepaint(covariant _MiniGridPainter old) => old.grid != grid;
}
