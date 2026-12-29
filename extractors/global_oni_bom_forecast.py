import pandas as pd
import asyncio
import sys
import warnings
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
import json
import os
from datetime import datetime, timedelta
import time
from curl_cffi.requests import AsyncSession
from import_utils import save_dataset, ensure_datasets_dir

# Offline compatibility.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
warnings.filterwarnings("ignore")

# ensure_datasets_dir is now imported from import_utils

class RateLimiter:
    """Simple rate limiter to prevent overwhelming the server"""
    def __init__(self, calls_per_second: float = 5.0):
        self.calls_per_second = calls_per_second
        self.min_interval = 1.0 / calls_per_second
        self.last_call = 0.0
        self._lock = asyncio.Lock()
    
    async def acquire(self):
        """Wait until it's safe to make another request"""
        async with self._lock:
            now = time.time()
            time_since_last = now - self.last_call
            if time_since_last < self.min_interval:
                await asyncio.sleep(self.min_interval - time_since_last)
            self.last_call = time.time()

class GlobalONIBOMForecastExtractor:
    def __init__(self):
        self.base_url = 'http://www.bom.gov.au/climate/ocean/outlooks/archive'
        self.archive_url = f'{self.base_url}/archive_index.json'
        self.filename = 'GLOBAL_CLIMATE_ONI_FORECAST'
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/89.0.4389.82 Safari/537.36'
        }
        
        # Cache directory
        self.cache_dir = Path('cache')
        self.cache_dir.mkdir(exist_ok=True)
        
        # Rate limiter
        self.rate_limiter = RateLimiter(calls_per_second=5.0)
    
    def _get_cache_path(self, key: str) -> Path:
        """Get the cache file path for a key"""
        cache_key = key.replace('/', '_').strip('_')
        return self.cache_dir / f"{cache_key}.json"
    
    async def _fetch_archive_dates(self, session: AsyncSession) -> list:
        """Fetch available archive dates from BOM"""
        cache_path = self._get_cache_path('archive_dates')

        # Check cache first
        if cache_path.exists():
            try:
                with open(cache_path, 'r') as f:
                    cached_data = json.load(f)
                    if datetime.fromisoformat(cached_data['timestamp']) > datetime.now() - timedelta(hours=1):
                        logger.info("Using cached archive dates")
                        return cached_data['dates']
            except Exception as e:
                logger.warning(f"Error reading cache for archive dates: {str(e)}")

        try:
            await self.rate_limiter.acquire()
            response = await session.get(self.archive_url)
            response.raise_for_status()
            data = response.json()
            dates_df = pd.json_normalize(data['archive_index']['data']['index'])
            dates = list(dates_df.iloc[:,0].astype(str))
            formatted_dates = [d[0:4]+d[5:7]+d[8:10] for d in dates]

            # Cache the dates
            try:
                cache_data = {
                    'timestamp': datetime.now().isoformat(),
                    'dates': formatted_dates
                }
                with open(cache_path, 'w') as f:
                    json.dump(cache_data, f)
            except Exception as e:
                logger.warning(f"Error caching archive dates: {str(e)}")

            logger.info(f"Found {len(formatted_dates)} dates in archive")
            return formatted_dates
        except Exception as e:
            logger.error(f"Error fetching archive dates: {str(e)}")
            raise
    
    async def _fetch_forecast_data(self, session: AsyncSession, date: str) -> Optional[pd.DataFrame]:
        """Fetch forecast data for a specific date"""
        cache_path = self._get_cache_path(f'forecast_{date}')

        # Check cache first
        if cache_path.exists():
            try:
                with open(cache_path, 'r') as f:
                    cached_data = json.load(f)
                    if datetime.fromisoformat(cached_data['timestamp']) > datetime.now() - timedelta(days=1):
                        logger.info(f"Using cached data for date {date}")
                        return pd.DataFrame(cached_data['data'])
            except Exception as e:
                logger.warning(f"Error reading cache for date {date}: {str(e)}")

        try:
            link = f'{self.base_url}/{date}/plumes/sstOutlooks.rnino34.json'
            await self.rate_limiter.acquire()
            response = await session.get(link)
            if response.status_code == 404:
                return None

            response.raise_for_status()
            raw = response.json()
            raw = raw['data']
            df = pd.json_normalize(raw['mean']).T
            df.columns = ['ForecastMean']

            try:
                df['ModelDate'] = raw['issue_date']
            except:
                df['ModelDate'] = raw['init_date']

            df = df.reset_index()
            df['ProbabilityLaNina'] = None
            df['ProbabilityNeutral'] = None

            for i in range(len(df.index)):
                x = raw['frequency'][df['index'][i]]
                df.loc[i,'ProbabilityLaNina'] = x['below −0.8'] / 100
                df.loc[i,'ProbabilityNeutral'] = x['neutral'] / 100

            df['ProbabilityElNino'] = 1 - df['ProbabilityLaNina'] - df['ProbabilityNeutral']

            # Cache the data
            try:
                cache_data = {
                    'timestamp': datetime.now().isoformat(),
                    'data': df.to_dict(orient='records')
                }
                with open(cache_path, 'w') as f:
                    json.dump(cache_data, f)
            except Exception as e:
                logger.warning(f"Error caching data for date {date}: {str(e)}")

            return df

        except Exception as e:
            logger.error(f"Error fetching forecast data for date {date}: {str(e)}")
            return None
    
    def _process_data(self, df_list: list) -> pd.DataFrame:
        """Process and combine all forecast data"""
        try:
            if not df_list:
                raise ValueError("No data was successfully fetched")
                
            data = pd.concat(df_list)
            logger.info(f"Processing {len(data)} rows of data")
            
            # Extract month and year from index
            data['PredictedMonth'] = data['index'].astype(str).apply(lambda x: x.split(' ')[0])
            data['PredictedYear'] = data['index'].astype(str).apply(lambda x: x.split(' ')[1])
            
            # Convert month names to numbers
            month_dict = {
                'Jan':1, 'Feb':2, 'Mar':3, 'Apr':4, 'May':5, 'Jun':6,
                'Jul':7, 'Aug':8, 'Sep':9, 'Oct':10, 'Nov':11, 'Dec':12
            }
            data['PredictedMonth'] = data['PredictedMonth'].map(month_dict)
            
            # Create forecast date
            data['ForecastDate'] = pd.to_datetime(
                data['PredictedYear'].astype(str) + '/' + 
                data['PredictedMonth'].astype(str) + '/10'
            )
            
            # Clean up and format data
            data = data.drop(['index'], axis=1)
            data = data.loc[data['ForecastDate']!='NaN',:]
            data.ModelDate = data.ModelDate.str.replace('20180825','2018-08-25')
            data['ModelDate'] = pd.to_datetime(data['ModelDate'])
            
            # Select and order columns
            data = data[[
                'ModelDate', 'PredictedMonth', 'PredictedYear', 'ForecastDate',
                'ForecastMean',
                'ProbabilityLaNina', 'ProbabilityNeutral', 'ProbabilityElNino'
            ]]
            data = data.sort_values(['ForecastDate', 'ModelDate']).reset_index(drop=True)
            
            return data
            
        except Exception as e:
            logger.error(f"Error processing data: {str(e)}")
            raise
    
    def _save_data(self, df: pd.DataFrame) -> None:
        """Save the DataFrame to a CSV file"""
        try:
            output_dir = ensure_datasets_dir()
            output_path = output_dir / f"{self.filename}.csv"
            save_dataset(df, output_path, index=False)
            logger.info(f"Data saved to {output_path}")
        except Exception as e:
            logger.error(f"Error saving data: {str(e)}")
            raise
    
    async def _process_dates(self, dates: List[str]) -> List[pd.DataFrame]:
        """Process dates concurrently with rate limiting"""
        async with AsyncSession(impersonate="chrome") as session:
            tasks = []
            for date in dates:
                task = asyncio.create_task(self._fetch_forecast_data(session, date))
                tasks.append(task)

            results = await asyncio.gather(*tasks)
            return [r for r in results if r is not None]
    
    async def extract_async(self) -> pd.DataFrame:
        """Main method to extract and process data asynchronously"""
        try:
            logger.info("Starting BOM ONI Forecast data extraction")

            async with AsyncSession(impersonate="chrome") as session:
                # Fetch archive dates
                dates = await self._fetch_archive_dates(session)

                # Process dates concurrently with rate limiting
                df_list = await self._process_dates(dates)

                logger.info(f"Successfully fetched data for {len(df_list)} out of {len(dates)} dates")

                # Process and combine data
                data = self._process_data(df_list)

                # Save data
                self._save_data(data)

                logger.info(f"Successfully extracted data up to {data.ModelDate.max()}")
                return data

        except Exception as e:
            logger.error(f"Failed to extract BOM ONI Forecast data: {str(e)}")
            raise
    
    def extract(self) -> pd.DataFrame:
        """Synchronous wrapper for the async extract method"""
        return asyncio.run(self.extract_async())

def run():
    """Entry point for the extractor"""
    with track_run("global_oni_bom_forecast") as stats:
        try:
            extractor = GlobalONIBOMForecastExtractor()
            df = extractor.extract()

            # Compatibility conversion: melt metric columns to dims.metric; include model_date in dims
            metric_cols = ["ForecastMean", "ProbabilityLaNina",
                           "ProbabilityNeutral", "ProbabilityElNino"]
            long = df.melt(
                id_vars=["ForecastDate", "ModelDate"],
                value_vars=metric_cols,
                var_name="metric",
                value_name="value",
            ).dropna(subset=["value"])
            long["date"] = pd.to_datetime(long["ForecastDate"]).dt.date
            long["dims"] = long.apply(
                lambda r: {
                    "metric": r["metric"],
                    "model_date": pd.to_datetime(r["ModelDate"]).strftime("%Y-%m-%d"),
                },
                axis=1,
            )
            long = long[["date", "value", "dims"]]
            result = record_series(long, series_id="GLOBAL_CLIMATE_ONI_FORECAST",
                                   run_id=stats["run_id"])
            stats["rows_written"] += result.rows_written
            stats["rows_added"]   += result.rows_added
            stats["rows_revised"] += result.rows_revised

            logger.info(f"Latest data point: {df.ModelDate.max()}")
            return df

        except Exception as e:
            logger.error(f"Error running BOM ONI Forecast extractor: {str(e)}")
            raise

if __name__ == "__main__":
    run()