from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import sys
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(os.path.join(parent_dir, 'scripts'))

from model_training import train_and_store_predictions

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    'nvda_model_training_v1',
    default_args=default_args,
    description='Trains LSTM model and updates MongoDB every 20 mins',
    schedule_interval=timedelta(minutes=20), # Runs every 20 minutes
    catchup=False,
    tags=['machine_learning', 'nvda'],
) as dag:

    training_task = PythonOperator(
        task_id='train_and_predict_nvda',
        python_callable=train_and_store_predictions,
    )

    training_task