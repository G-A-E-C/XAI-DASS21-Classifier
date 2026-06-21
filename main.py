#!/usr/bin/env python3
"""DASS21-XAI Classifier — CLI entry point.

Usage:
    python main.py load <csv_path>
    python main.py train
    python main.py predict <csv_path>
    python main.py explain <idx> [--output <path>]
    python main.py export <output_path>
    python main.py status
"""

import argparse
import sys

import pandas as pd

from src.pipeline.orchestrator import PipelineOrchestrator
from src.utils.logger import Logger


def main() -> None:
    parser = argparse.ArgumentParser(
        description="DASS21-XAI Classifier — Clasificación y explicación de DASS-21"
    )
    parser.add_argument(
        "--log", default="dass21_xai.log", help="Archivo de log (default: dass21_xai.log)"
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("load", help="Cargar dataset DASS-21 desde CSV")

    subparsers.add_parser("train", help="Entrenar modelo Random Forest")

    predict_parser = subparsers.add_parser("predict", help="Predecir nuevas muestras")
    predict_parser.add_argument("csv_path", help="Ruta al CSV con nuevas muestras")

    explain_parser = subparsers.add_parser("explain", help="Generar gráfico SHAP waterfall")
    explain_parser.add_argument("idx", type=int, help="Índice de la muestra a explicar")
    explain_parser.add_argument(
        "--output", "-o", default=None, help="Ruta para guardar el gráfico PNG"
    )

    export_parser = subparsers.add_parser("export", help="Exportar resultados a CSV")
    export_parser.add_argument("output_path", help="Ruta de salida (sin extensión)")

    subparsers.add_parser("status", help="Mostrar estado actual del pipeline")

    args = parser.parse_args()

    logger = Logger(log_file=args.log)
    pipeline = PipelineOrchestrator(logger=logger)

    if args.command == "load":
        csv_path = input("Ruta del archivo CSV: ").strip()
        try:
            pipeline.run_load(csv_path)
            print(f"Datos cargados. Estado: {pipeline.get_state()}")
            print("Ejecute 'train' para entrenar el modelo.")
        except Exception as e:
            logger.error("Error al cargar datos: %s", e)
            sys.exit(1)

    elif args.command == "train":
        try:
            result = pipeline.run_train()
            print(f"F1-Score: {result['metrics']['f1']:.4f}")
            print(f"Precisión: {result['metrics']['precision']:.4f}")
            print(f"Recall: {result['metrics']['recall']:.4f}")
            cv = result["cross_validation"]
            print(f"CV F1: {cv['average']['f1']:.4f} ± {cv['std']['f1_std']:.4f}")
            state = pipeline.get_state()
            print(f"Estado: {state}")
            if state == "DIAGNÓSTICO_GENERADO":
                print("Puede ejecutar 'explain' o 'export'.")
            else:
                print("F1 por debajo del umbral. Modo explicación no disponible.")
        except RuntimeError as e:
            logger.error("Error al entrenar: %s", e)
            sys.exit(1)

    elif args.command == "predict":
        try:
            X_new = pd.read_csv(args.csv_path)
            predictions, explanations = pipeline.run_predict(X_new)
            print(f"Predicciones ({len(predictions)} muestras):")
            for i, pred in enumerate(predictions[:10]):
                print(f"  [{i}] {pred}")
            if len(predictions) > 10:
                print(f"  ... y {len(predictions) - 10} más")
            if explanations is not None:
                print("Explicaciones SHAP disponibles para cada predicción.")
        except (RuntimeError, FileNotFoundError) as e:
            logger.error("Error al predecir: %s", e)
            sys.exit(1)

    elif args.command == "explain":
        try:
            X_input = pipeline.X_test
            if X_input is None:
                logger.error("No hay datos de prueba. Ejecute load y train primero.")
                sys.exit(1)
            explanations, fig = pipeline.run_explain(
                X_input, idx=args.idx, save_path=args.output
            )
            shap_val = explanations[args.idx]
            print(f"Muestra [{args.idx}] explicada")
            print(f"  Base value: {shap_val['base_value']:.4f}")
            top_features = sorted(
                zip(shap_val["feature_names"], shap_val["values"]),
                key=lambda x: abs(x[1]),
                reverse=True,
            )[:5]
            print("  Top 5 features por contribución SHAP:")
            for feat, val in top_features:
                print(f"    {feat}: {val:+.4f}")
            if args.output:
                print(f"  Gráfico guardado en: {args.output}")
        except RuntimeError as e:
            logger.error("Error al explicar: %s", e)
            sys.exit(1)

    elif args.command == "export":
        try:
            result = pipeline.run_export(args.output_path)
            if result:
                print(f"Reporte exportado en: {result}")
            else:
                print("No hay datos para exportar. Ejecute load y train primero.")
        except Exception as e:
            logger.error("Error al exportar: %s", e)
            sys.exit(1)

    elif args.command == "status":
        print(f"Estado del pipeline: {pipeline.get_state()}")


if __name__ == "__main__":
    main()
