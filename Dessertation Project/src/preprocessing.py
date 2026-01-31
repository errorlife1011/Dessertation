import pandas as pd


def load_and_clean_data(path):
    df = pd.read_csv(path)
    df = df.drop_duplicates()

    df['Timestamp'] = pd.to_datetime(df['Timestamp'], errors='coerce')
    df = df.dropna(subset=['Timestamp'])

    df['Amount'] = df['Amount'].fillna(0)
    df['ProductID'] = df['ProductID'].fillna('UNKNOWN')

    df = df.sort_values(by=['UserID', 'Timestamp']).reset_index(drop=True)
    return df


def create_session_level_data(df):
    session_df = df.groupby(['UserID', 'SessionID']).agg(
        session_start=('Timestamp', 'min'),
        session_end=('Timestamp', 'max'),
        total_events=('EventType', 'count'),
        unique_products=('ProductID', 'nunique'),
        add_to_cart_events=('EventType', lambda x: (x == 'add_to_cart').sum()),
        total_amount=('Amount', 'sum')
    ).reset_index()

    session_df['session_duration_sec'] = (
        session_df['session_end'] - session_df['session_start']
    ).dt.total_seconds()

    session_df = session_df[session_df['session_duration_sec'] >= 0]
    return session_df
