import numpy as np


def create_user_features(session_df):
    user_features = session_df.groupby('UserID').agg(
        total_sessions=('SessionID', 'nunique'),
        total_events=('total_events', 'sum'),
        avg_session_duration=('session_duration_sec', 'mean'),
        avg_events_per_session=('total_events', 'mean'),
        avg_unique_products=('unique_products', 'mean'),
        total_add_to_cart=('add_to_cart_events', 'sum'),
        total_revenue=('total_amount', 'sum'),
        first_activity=('session_start', 'min'),
        last_activity=('session_end', 'max')
    ).reset_index()

    reference_date = user_features['last_activity'].max()
    user_features['recency_days'] = (
        reference_date - user_features['last_activity']
    ).dt.days

    user_features['events_per_session'] = (
        user_features['total_events'] / user_features['total_sessions']
    )

    user_features['add_to_cart_rate'] = (
        user_features['total_add_to_cart'] / user_features['total_sessions']
    )

    user_features.replace([np.inf, -np.inf], 0, inplace=True)
    user_features.fillna(0, inplace=True)

    return user_features.drop(columns=['first_activity', 'last_activity'])
