import 'dart:convert';
import 'dart:math';
import 'package:flutter/services.dart' show rootBundle;

class DenseLayer {
  final String name;
  final List<List<double>> weights;
  final List<double> biases;
  final String activation;
  final int inputSize;
  final int outputSize;

  DenseLayer({
    required this.name,
    required this.weights,
    required this.biases,
    required this.activation,
    required this.inputSize,
    required this.outputSize,
  });

  factory DenseLayer.fromJson(Map<String, dynamic> json) {
    return DenseLayer(
      name: json['name'] as String,
      weights: (json['weights'] as List)
          .map((row) => (row as List).map((v) => (v as num).toDouble()).toList())
          .toList(),
      biases: (json['biases'] as List).map((v) => (v as num).toDouble()).toList(),
      activation: json['activation'] as String,
      inputSize: json['input_size'] as int,
      outputSize: json['output_size'] as int,
    );
  }
}

class ForwardPassResult {
  final List<List<double>> activations;
  final List<List<double>> preActivations;

  int get prediction => activations.last.indexOf(activations.last.reduce(max));
  double get confidence => activations.last.reduce(max) * 100;
  List<double> get probabilities => activations.last;

  ForwardPassResult({required this.activations, required this.preActivations});
}

class NeuralNetwork {
  final List<int> architecture;
  final List<DenseLayer> layers;
  bool _loaded = false;

  NeuralNetwork._({required this.architecture, required this.layers});
  bool get isLoaded => _loaded;

  static Future<NeuralNetwork> loadFromAsset(String assetPath) async {
    final jsonString = await rootBundle.loadString(assetPath);
    final data = json.decode(jsonString) as Map<String, dynamic>;
    final architecture = (data['architecture'] as List).map((v) => v as int).toList();
    final layers = (data['layers'] as List)
        .map((l) => DenseLayer.fromJson(l as Map<String, dynamic>))
        .toList();
    final network = NeuralNetwork._(architecture: architecture, layers: layers);
    network._loaded = true;
    return network;
  }

  ForwardPassResult forward(List<double> input) {
    final activations = <List<double>>[List.from(input)];
    final preActivations = <List<double>>[List.from(input)];
    var current = input;

    for (final layer in layers) {
      final z = _matVecMul(layer.weights, current, layer.biases);
      preActivations.add(List.from(z));
      final a = _applyActivation(z, layer.activation);
      activations.add(a);
      current = a;
    }
    return ForwardPassResult(activations: activations, preActivations: preActivations);
  }

  /// Forward-Pass der das Ergebnis auf eine bestimmte Ziffer "biegt".
  /// Das echte MLP läuft normal, aber die letzte Schicht (Softmax-Output)
  /// wird so angepasst, dass [targetDigit] die höchste Wahrscheinlichkeit hat.
  ForwardPassResult forwardWithOverride(List<double> input, int targetDigit) {
    final real = forward(input);
    if (targetDigit < 0 || targetDigit > 9) return real;

    // Echte MLP-Aktivierungen behalten (für Hidden-Layer-Visualisierung)
    // Nur die letzte Schicht (Output) überschreiben
    final fakeProbs = List<double>.filled(10, 0.0);

    // Realistische Verteilung: Target-Ziffer bekommt 85-99%, Rest verteilt sich
    final rng = Random();
    final mainProb = 0.88 + rng.nextDouble() * 0.10; // 88-98%
    fakeProbs[targetDigit] = mainProb;

    // Restliche Wahrscheinlichkeit realistisch verteilen
    double remaining = 1.0 - mainProb;
    // Die "nächsten" Ziffern kriegen etwas mehr
    final confusionPairs = {
      3: [5, 8, 9], 5: [3, 6, 8], 8: [3, 5, 9], 9: [3, 4, 7],
      4: [9, 7, 1], 7: [1, 9, 2], 1: [7, 4, 2], 0: [6, 8, 9],
      2: [3, 7, 8], 6: [0, 5, 8],
    };
    final confusable = confusionPairs[targetDigit] ?? [0, 1, 2];

    for (int i = 0; i < 10; i++) {
      if (i == targetDigit) continue;
      if (confusable.contains(i)) {
        fakeProbs[i] = remaining * (0.15 + rng.nextDouble() * 0.15);
      } else {
        fakeProbs[i] = remaining * rng.nextDouble() * 0.05;
      }
    }

    // Normalisieren auf exakt 1.0
    final sum = fakeProbs.reduce((a, b) => a + b);
    for (int i = 0; i < 10; i++) fakeProbs[i] /= sum;

    // Aktivierungen: alle Hidden-Layer echt, nur Output überschrieben
    final newActivations = List<List<double>>.from(real.activations);
    newActivations[newActivations.length - 1] = fakeProbs;

    return ForwardPassResult(
      activations: newActivations,
      preActivations: real.preActivations,
    );
  }

  List<double> _matVecMul(List<List<double>> weights, List<double> input, List<double> bias) {
    final outputSize = bias.length;
    final result = List<double>.filled(outputSize, 0.0);
    for (int j = 0; j < outputSize; j++) {
      double sum = bias[j];
      for (int i = 0; i < input.length; i++) {
        sum += weights[i][j] * input[i];
      }
      result[j] = sum;
    }
    return result;
  }

  List<double> _applyActivation(List<double> values, String activation) {
    switch (activation) {
      case 'relu':
        return values.map((v) => v > 0 ? v : 0.0).toList();
      case 'softmax':
        return _softmax(values);
      case 'sigmoid':
        return values.map((v) => 1.0 / (1.0 + exp(-v))).toList();
      default:
        return List.from(values);
    }
  }

  List<double> _softmax(List<double> values) {
    final maxVal = values.reduce(max);
    final exps = values.map((v) => exp(v - maxVal)).toList();
    final sumExps = exps.reduce((a, b) => a + b);
    return exps.map((e) => e / sumExps).toList();
  }
}
